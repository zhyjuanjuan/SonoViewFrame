"""Train and evaluate the hospital video classifier with optional evidence modules."""
import argparse
import os

if os.name != "nt":
    import fcntl
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from additional_video_evidence_extended import SpatialEvidence, TemporalEvidence
import timm
from torch.nn import functional as F
from torch.utils.data import DataLoader

from cache_video_factorial import rows,video_records,file_hash
from run_unfrozen_video_ladder import Cases,Ladder,pack
from run_video_factorial import FrameEvidence,MASKS,batch_loss,pooled_grid,save_json


def clinical_sources(data,work,split):
    meta= {}
    for name in (("test","challenge_test") if split=="test" else (split,)):
        for r in rows(data/"manifests"/"merged"/name/"videos.csv"):
            meta[r["video_sha256"]]=r["source_dataset"]
    allowed={"医院新采集","长庚旧","长庚新增","长庚新增|长庚旧","长庚旧|长庚新增"}
    blocked=json.loads((Path(__file__).parent/"factorial_excluded_handheld_manifest.json").read_text())["by_split"]
    excluded=set().union(*map(set,blocked.values()))
    paths,rec=video_records(data,work,split,all_training_frames=True)
    pos=0
    cases=[]; keys=[]; overlap=[]; indices=[]
    for i,vid in enumerate(rec["ids"]):
        n=int(rec["lengths"][i]);next_pos=pos+n
        if vid in excluded:
            overlap.append(vid)
        elif meta[vid] not in allowed:
            raise ValueError(f"Unexpected source for {vid}: {meta[vid]}")
        else:
            keys.append(vid)
            indices.append(rec["indices"][pos:next_pos].tolist())
            cases.append((paths[pos:next_pos],int(rec["labels"][i]),rec["scores"][pos:next_pos].tolist()))
        pos=next_pos
    if split=="test":
        assert not overlap and len(keys)==91
    return cases,keys,overlap,indices


def loader(cases,data,seed,train,frames,batch,workers):
    gen=torch.Generator().manual_seed(seed)
    return DataLoader(Cases(cases,data,160,frames,train),batch_size=batch,shuffle=train,
                      collate_fn=pack,num_workers=workers,persistent_workers=workers>0,
                      pin_memory=True,generator=gen)


FIVE_MASKS = tuple(a+b+c+'0'+d for a in '01' for b in '01' for c in '01' for d in '01')
LEGACY_MASKS = ('11111', '11110', '11101', '11011', '10111', '01111', '11100', '11010', '10110', '01110', '11001', '10101', '01101', '10011', '01011', '00111', '00000')

class Network(nn.Module):
    def __init__(self,init,code,seed,arch,extra="00"):
        super().__init__()
        self.rep = timm.create_model(arch, pretrained=init is not None, num_classes=20, pretrained_cfg_overlay={"file": str(init), "hf_hub_id": None, "url": ""})
        channels = self.rep.num_features
        self.head=FrameEvidence(code,seed,4*channels)
        self.spatial = SpatialEvidence(channels) if extra[0]=="1" else None
        self.temporal = TemporalEvidence(channels) if extra[1]=="1" else None
        self.register_buffer("ref",torch.zeros(20,channels))
        self.register_buffer("present",torch.zeros(20,dtype=torch.bool))

    def features(self,pixels,video=False):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            fmap=self.rep.forward_features(pixels)
            raw=self.rep.forward_head(fmap).float()
            if video and self.spatial is not None:
                raw = raw + self.spatial(fmap).float()
        grid=F.adaptive_avg_pool2d(fmap.float(),2).flatten(1)
        return grid,raw

    def video(self,x,mask):
        grids=[];raw=[]
        for part in x[mask].split(64 if self.training else 48):
            h,z=self.features(part,video=True);grids.append(h);raw.append(z)
        h,z=torch.cat(grids),torch.cat(raw)
        ph=h.new_zeros((*mask.shape,h.shape[-1])); pz=z.new_zeros((*mask.shape,20))
        ph[mask]=h;pz[mask]=z
        if self.temporal is not None:
            pz = pz + self.temporal(pooled_grid(ph),mask)
        return self.head(ph,pz,mask,(self.ref.clone(),self.present.clone()))

    @torch.no_grad()
    def update_bank(self,grid,y):
        sums=F.one_hot(y,20).float().T @ F.normalize(pooled_grid(grid.detach()),dim=-1)
        current=F.normalize(sums,dim=-1)
        nonempty=sums.abs().sum(-1)>0
        has=self.present & nonempty
        self.ref[has]=F.normalize(.9*self.ref[has]+.1*current[has],dim=-1)
        self.ref[nonempty & ~self.present]=current[nonempty & ~self.present]
        self.present |= nonempty

    @torch.inference_mode()
    def rebuild_bank(self,images):
        self.eval()
        sums=torch.zeros_like(self.ref)
        for x,y,_,mask in images:
            h,_=self.features(x[mask].cuda(non_blocking=True))
            sums+=F.one_hot(y.cuda(),20).float().T @ F.normalize(pooled_grid(h),dim=-1)
        self.ref.copy_(F.normalize(sums,dim=-1))
        self.present.copy_(sums.abs().sum(-1)>0)


@torch.inference_mode()
def eval_video(net,stream,details=False):
    net.eval()
    preds=[];labels=[]; chosen=[]
    for x,y,s,m in stream:
        z,q=net.video(x.cuda(non_blocking=True),m.cuda(non_blocking=True))
        preds.append(z.cpu());labels.append(y)
        if details and q is not None:
            surv=q.sigmoid().cpu()
            probs=torch.cat((1-surv[...,:1],surv[...,:-1]-surv[...,1:],surv[...,-1:]),dim=-1)
            ex=surv.sum(-1)
            for j,mm in enumerate(m):
                expected=ex[j,mm]
                score=expected.amin(-1)
                ix=torch.where(score==score.max())[0]
                t=int(ix[expected[ix].mean(-1).argmax()])
                chosen.append(dict(position=t,predicted_1_5=(probs[j,t].argmax(-1)+1).tolist(),
                                   expected_1_5=(expected[t]+1).tolist(),both_support=probs[j,t,:,-1].tolist(),
                                   doctor_0_4=s[j,t].tolist()))
    z,y=torch.cat(preds),torch.cat(labels)
    result=dict(acc=float(z.argmax(-1).eq(y).float().mean()),nll=float(F.cross_entropy(z,y)))
    if details:
        result.update(targets=y.tolist(),probabilities=z.softmax(-1).tolist(),
                      predictions=z.argmax(-1).tolist(),recommendations=chosen)
    return result


def main(a):
    fallback=Path(__file__).parent/"weights"/a.init.name
    if fallback.exists():a.init=fallback
    torch.set_num_threads(1)
    torch.manual_seed(a.seed);np.random.seed(a.seed);random.seed(a.seed)
    net=Network(a.init,a.mask[:3],a.seed,a.arch,a.mask[3:]).cuda()
    assert all(p.requires_grad for p in net.parameters())
    out=a.output/str(a.seed)/a.mask
    out.mkdir(parents=True,exist_ok=True)
    model_path=out/"selected.pt"
    if a.test:
        if (out/"test.json").exists():return
        cases,ids,_,indices=clinical_sources(a.data,a.work,"test")
        net.load_state_dict(torch.load(model_path,weights_only=True,map_location="cpu"))
        test_stream=loader(cases,a.data,a.seed+4,False,a.test_frames,1,a.workers)
        report=eval_video(net,test_stream,True)
        for row,idx,sample in zip(report["recommendations"],indices,cases):
            row["original_frame_index"]=idx[row["position"]]
            row["image_relative_path"]=sample[0][row["position"]]
        report.update(ids=ids,seed=a.seed,mask=a.mask,checkpoint_sha256=file_hash(model_path),
                      video_test_manifest_sha256=file_hash(a.work/"video_test.csv"))
        save_json(out/"test.json",report);return
    if (out/"fit.json").exists():return
    train,tids,blocked,_=clinical_sources(a.data,a.work,"train")
    val,vids,vblocked,_=clinical_sources(a.data,a.work,"val")
    test_ids={r["video_sha256"] for r in rows(a.work/"video_test.csv")}
    assert len(tids)==501 and len(vids)==98 and len(test_ids)==91
    assert len(blocked)==1 and not vblocked
    assert not (set(tids)&set(vids) or test_ids & (set(tids)|set(vids)))
    video=loader(train,a.data,a.seed+10,True,8,8,a.workers)
    val_loader=loader(val,a.data,a.seed+20,False,8,8,a.workers)
    images=known=None
    if True:
        table=rows(a.data/"manifests/hospital_static/images/train.csv")
        stills=[([r["image_relative_path"]],int(r["class_id"]),[[-1,-1]]) for r in table if r["classification20_mask"]=="1"]
        images=loader(stills,a.data,a.seed+30,True,1,32,a.workers)
        known=loader(stills,a.data,a.seed+40,False,1,64,a.workers)
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    best=None;history=[]
    for epoch in range(a.epochs):
        net.train()
        si=iter(images) if images else None
        epoch_loss=0.;epoch_batches=0
        for x,y,r,m in video:
            x,y,r,m=(v.cuda(non_blocking=True) for v in (x,y,r,m))
            opt.zero_grad(set_to_none=True)
            if si is not None:
                try: sx,sy,_,sm=next(si)
                except StopIteration:
                    si=iter(images);sx,sy,_,sm=next(si)
                sh,sz=net.features(sx[sm].cuda(non_blocking=True))
                sy=sy.cuda(non_blocking=True)
                net.update_bank(sh,sy)
                static_loss=F.cross_entropy(sz,sy)
            z,q=net.video(x,m)
            loss=batch_loss(z,q,y,r,m)
            if si is not None:loss=.5*(loss+static_loss)
            loss.backward();opt.step()
            epoch_loss+=float(loss.detach());epoch_batches+=1
        if known:net.rebuild_bank(known)
        score=eval_video(net,val_loader)
        history.append(dict(epoch=epoch+1,train_loss=epoch_loss/max(epoch_batches,1),learning_rate=opt.param_groups[0]["lr"],**score))
        save_json(out/"history.json",dict(seed=a.seed,mask=a.mask,requested_epochs=a.epochs,history=history))
        key=(score["acc"],-score["nll"])
        if best is None or key>best:
            best=key;selected=epoch+1
            part=model_path.with_suffix(".partial")
            torch.save(net.state_dict(),part);part.replace(model_path)
        print(a.seed,a.mask,history[-1],flush=True)
    save_json(out/"fit.json",dict(seed=a.seed,mask=a.mask,train_videos=len(train),val_videos=len(val),
                  fitted_epochs=len(history),requested_epochs=a.epochs,selected_epoch=selected,history=history,
                  afc_kernel=int(os.environ.get("AFC_KERNEL","3")),static_training="all configurations",
                  trainable_params=sum(p.numel() for p in net.parameters()),excluded_handheld_ids=blocked,
                  val_sampling="8 uniform",test_sampling=f"{a.test_frames} uniform" if a.test_frames else "all retained",
                  afc_kernel_size=int(os.environ.get("AFC_KERNEL","3")),learning_rate=a.lr,initializer_sha256=file_hash(a.init)))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("data","work","init","output"):p.add_argument(name,type=Path)
    p.add_argument("--seed",type=int,required=True)
    p.add_argument("--arch",choices=["repvit_m0_9","fastvit_t8","mobileone_s0","repvit_m1_0","repvit_m1_5"],required=True)
    p.add_argument("--mask",choices=FIVE_MASKS,required=True)
    p.add_argument("--workers",type=int,default=2)
    p.add_argument("--test",action="store_true")
    p.add_argument("--test-frames", type=int, default=0, help="Maximum number of uniformly sampled frames. Zero uses all frames.")
    p.add_argument("--epochs",type=int,default=100)
    p.add_argument("--lr", type=float, default=0.00025)
    a=p.parse_args()
    if a.test_frames < 0 or a.lr <= 0 or a.epochs<=0:
        p.error("Expected a nonnegative frame limit and a positive learning rate.")
    directory=a.output/str(a.seed)/a.mask
    directory.mkdir(parents=True,exist_ok=True)
    with (directory/("test.lock" if a.test else "fit.lock")).open("a") as scope:
        if os.name != "nt":
            fcntl.flock(scope, fcntl.LOCK_EX)
        main(a)
