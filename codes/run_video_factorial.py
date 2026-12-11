import os
"""Fit each static-reference / ordinal pooling / consensus-gate combination independently."""
import argparse
import itertools
import json
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


MASKS = ["".join(m) for m in itertools.product("01", repeat=3)]


def save_json(path, payload):
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps(payload, allow_nan=False), encoding="utf-8")
    partial.replace(path)


class Clips:
    def __init__(self, data):
        self.ids = data["ids"]
        self.features = data["features"].cuda()
        self.z = data["logits"].cuda()
        self.grades = data["scores"].cuda()
        self.y = data["labels"].cuda()
        self.n = data["lengths"].cuda()
        self.starts = self.n.cumsum(0) - self.n
        self.indices = data["indices"].cuda()
        assert self.n.sum() == self.z.size(0) == self.features.size(0)
        assert self.features.size(1) == 384*4 and self.z.size(1) == 20

    def items(self, ids):
        lengths = self.n[ids]
        step = torch.arange(int(lengths.max()), device="cuda")[None, :]
        mask = step < lengths[:, None]
        offsets = self.starts[ids,None] + step.minimum(lengths[:,None]-1)
        return (self.features[offsets].float(), self.z[offsets], self.grades[offsets].long(),
                self.y[ids], mask, self.indices[offsets])


def pooled_grid(x):

    return x.reshape(*x.shape[:-1], x.shape[-1] // 4, 4).mean(-1)


def reference_bank(static):
    labels = static["labels"].cuda()
    x = F.normalize(pooled_grid(static["features"].float().cuda()), dim=-1)
    onehot = F.one_hot(labels, 20).float()
    return F.normalize(onehot.T @ x, dim=-1), onehot.any(0)


class OrdinalScorer(nn.Module):
    def __init__(self, grid_width=1536):
        super().__init__()
        self.proj = nn.Sequential(nn.LayerNorm(grid_width), nn.Linear(grid_width, 96), nn.GELU(), nn.Linear(96, 2))
        self.intercept = nn.Parameter(torch.full((2,), -1.5))
        self.increments = nn.Parameter(torch.zeros(2, 3))

    def forward(self, x):
        cut = torch.cat((self.intercept[:, None], self.intercept[:, None] +
                         F.softplus(self.increments).cumsum(-1)), dim=-1)
        return self.proj(x)[..., None] - cut


class FrameEvidence(nn.Module):
    def __init__(self, code, seed, grid_width=1536):
        super().__init__()
        self.static, self.ordinal, self.consensus = (c == "1" for c in code)
        if self.static:
            self.static_scale = nn.Parameter(torch.tensor(1.))
        if self.ordinal:
            torch.manual_seed(seed+101)
            self.scorer = OrdinalScorer(grid_width)
            self.q_scale = nn.Parameter(torch.tensor(0.))
        if self.consensus:
            torch.manual_seed(seed+202)
            self.reliability = nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,1))
            self.mix = nn.Parameter(torch.tensor(-1.))

    def forward(self, x, logits, mask, bank):
        n = mask.sum(1, keepdim=True)
        base = (logits * mask[...,None]).sum(1) / n
        descriptor = F.normalize(pooled_grid(x), dim=-1)
        frame_logits = logits
        if self.static:
            prototypes, present = bank
            sim = descriptor @ prototypes.T

            sim = (sim - sim[...,present].mean(-1,keepdim=True)) * present
            frame_logits = frame_logits + F.softplus(self.static_scale)*sim
        uniform = mask.float()/n
        ordinal_logits = None
        w = uniform
        if self.ordinal:
            ordinal_logits = self.scorer(x)
            expected = ordinal_logits.sigmoid().mean(-1)

            rank = expected.mean(-1) if os.environ.get("DSA_COMBINE") == "mean" else expected.amin(-1)
            guided = (4*rank).masked_fill(~mask,-torch.inf).softmax(1)
            w = uniform.lerp(guided, self.q_scale.sigmoid())
        prediction = (frame_logits*w[...,None]).sum(1)
        if self.consensus:
            frame_p = frame_logits.softmax(-1)
            top2 = frame_p.topk(2).values
            center = F.normalize((descriptor * uniform[...,None]).sum(1),dim=-1)
            p = (frame_p * uniform[...,None]).sum(1)
            agree = frame_p.gather(-1,p.argmax(-1)[:,None,None].expand(-1,frame_p.size(1),1)).squeeze(-1)
            evidence = torch.stack((top2[...,0], top2[...,0]-top2[...,1],
                                  -(frame_p*frame_p.clamp_min(1e-8).log()).sum(-1)/3,
                                  (descriptor*center[:,None,:]).sum(-1), agree), -1)
            reliability = self.reliability(evidence).squeeze(-1)
            rw = (w.clamp_min(1e-12).log()+reliability).masked_fill(~mask,-torch.inf).softmax(1)

            pooled = (frame_p * rw[...,None]).sum(1).clamp_min(1e-8).log()
            prediction = prediction.lerp(pooled, self.mix.sigmoid())
        if not (self.static or self.ordinal or self.consensus):
            prediction = base
        return prediction, ordinal_logits


def batch_loss(pred, ordinal, y, doctor, mask):
    loss = F.cross_entropy(pred,y)
    if ordinal is not None:
        observed = (doctor >= 0) & mask[...,None]
        if observed.any():
            target = (doctor[observed][:,None]>torch.arange(4, device=y.device)).float()
            loss = loss + .4*F.binary_cross_entropy_with_logits(ordinal[observed],target)
    return loss


@torch.inference_mode()
def evaluate(model, data, bank, details=False):
    model.eval()
    predictions, targets, score_mae = [], [], []
    recommendations = []
    for ids in torch.arange(len(data.ids), device="cuda").split(6):
        x,z,doctor,y,mask,frame_indices = data.items(ids)
        pred, ordinal = model(x,z,mask,bank)
        predictions.append(pred.cpu())
        targets.append(y.cpu())
        if ordinal is not None:
            survival = ordinal.sigmoid()
            expected = survival.sum(-1)
            valid = (doctor>=0) & mask[...,None]
            score_mae.extend((expected-doctor).abs()[valid].cpu().tolist())
            if details:
                dist = torch.cat((1-survival[...,:1],survival[...,:-1]-survival[...,1:],survival[...,-1:]),-1)
                for j, vid_index in enumerate(ids.tolist()):
                    valid_exp = expected[j,mask[j]]
                    grade = dist[j,mask[j]].argmax(-1)
                    key = valid_exp.amin(-1)
                    choices = torch.where(key==key.max())[0]
                    idx = int(choices[valid_exp[choices].mean(-1).argmax()])
                    recommendations.append(dict(video=data.ids[vid_index],
                        frame_index=int(frame_indices[j,idx]), grades_1_5=(grade[idx]+1).tolist(),
                        both_predicted_max=bool((grade[idx]==4).all()),
                        probabilities_of_max=dist[j,idx,:,-1].tolist(),
                        doctor_grades_0_4=doctor[j,idx].tolist()))
    z, y = torch.cat(predictions), torch.cat(targets)
    result = dict(acc=float((z.argmax(-1)==y).float().mean()),nll=float(F.cross_entropy(z,y)),
                  score_mae=sum(score_mae)/len(score_mae) if score_mae else None)
    if details:
        result.update(ids=data.ids, targets=y.tolist(), predictions=z.argmax(-1).tolist(),
                      probabilities=z.softmax(-1).tolist(), recommendations=recommendations)
    return result


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--test",action="store_true")
    a = p.parse_args()
    directory = a.output / str(a.seed)
    load = lambda part: torch.load(directory/f"cache_{part}.pt", map_location="cpu",weights_only=True)
    train_data, val_data, static_data = (load(part) for part in ("train","val","static"))
    sha = train_data["checkpoint_sha256"]
    assert sha == val_data["checkpoint_sha256"] == static_data["checkpoint_sha256"]
    assert not set(train_data["ids"]) & set(val_data["ids"])
    bank = reference_bank(static_data)
    train, val = Clips(train_data), Clips(val_data)
    if a.test:
        if not all((directory/f"lock_{s}.json").exists() for s in MASKS):
            raise RuntimeError("Fit and lock all eight independent configurations before testing")
        data = load("test")
        assert sha == data["checkpoint_sha256"]
        assert len(data["ids"])==91 and not set(data["ids"]) & (set(train.ids) | set(val.ids))
        test = Clips(data)
    for mask_code in MASKS:
        state_file = directory / f"head_{mask_code}.pt"
        lock_file = directory / f"lock_{mask_code}.json"
        dest = directory / f"test_{mask_code}.json"
        if (a.test and dest.exists()) or (not a.test and lock_file.exists()):
            continue
        model = FrameEvidence(mask_code, a.seed).cuda()
        if a.test:
            model.load_state_dict(torch.load(state_file,map_location="cpu",weights_only=True))
            result = evaluate(model,test,bank,True)
            result.update(seed=a.seed,mask=mask_code,checkpoint_sha256=sha,
                          video_test_manifest_sha256=data["video_test_manifest_sha256"])
            save_json(dest,result)
            print("test",a.seed,mask_code,result["acc"],flush=True)
            continue
        parameters = list(model.parameters())
        opt = torch.optim.AdamW(parameters, lr=.001, weight_decay=.01) if parameters else None
        generator = torch.Generator(device="cuda").manual_seed(a.seed + 303)
        best, history = None, []
        for epoch in range(1, (18 if opt else 1)+1):
            if opt:
                model.train()
                for ids in torch.randperm(len(train.ids), device="cuda",generator=generator).split(16):
                    x,z,doctor,y,mask,_ = train.items(ids)
                    pred,ordinal=model(x,z,mask,bank)
                    opt.zero_grad(set_to_none=True)
                    batch_loss(pred,ordinal,y,doctor,mask).backward()
                    opt.step()
            m = evaluate(model,val,bank)
            history.append(dict(epoch=epoch,**m))
            key = (m["acc"], -m["nll"])
            if best is None or key>best:
                best = key
                selected=epoch
                partial=state_file.with_suffix(".partial")
                torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},partial)
                partial.replace(state_file)
        save_json(lock_file,dict(seed=a.seed,mask=mask_code,selection_epoch=selected,history=history,
                                 checkpoint_sha256=sha))
        print("lock",a.seed,mask_code,selected,history[selected-1],flush=True)


if __name__=="__main__":
    main()
