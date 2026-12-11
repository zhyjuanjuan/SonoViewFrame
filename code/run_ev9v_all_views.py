"""Evaluate 5+Other on all official cases or fine-tune a new nine-way target head."""
import argparse
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from run_unfrozen_video_ladder import Cases, Ladder, pack, read
from run_native_image_video_baselines import Ladder as Native

BASE = Path(os.environ.get("MIDL_VENDOR_ROOT", "vendors"))
DATA = BASE / "all_views_native"
WEIGHTS = Path(os.environ.get("MIDL_INITIALIZERS", "weights"))
WORK = Path(os.environ.get("MIDL_MANIFEST_ROOT", "manifests"))
MAPPED = (2,3,4,5,6)
VIEWS = ("PLHLA","PASA","PMPALA","PMVLSA","PPMLSA","PMASA","A4C","A5C","SC4C")
JOINT = {"omnimae","omnivore","ivvit"}


def dump(path, obj):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,indent=2))
    tmp.replace(path)


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("--method",required=True)
    ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--protocol",choices=["native9","locked6","direct6","adapt6"],required=True)
    ap.add_argument("--test",action="store_true")
    a=ap.parse_args()
    if a.protocol in ("locked6","direct6"):
        assert a.test
    if a.protocol == "native9":
        assert a.method in ("repvit_m0_9","fastvit_t8")
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    out=BASE/"all_view_results"/a.protocol/a.method/str(a.seed)
    out.mkdir(exist_ok=True,parents=True)
    joint=a.method in JOINT
    current = a.method=="joint111"
    clean = a.protocol in ("direct6","adapt6")
    if current:
        from train_video_factorial_e2e import Network
        net,frames=Network(WEIGHTS/"repvit_m0_9.safetensors","111",a.seed),8
        hospital=BASE/"locked_501_hospital"/f"joint111_{a.seed}.pt"
    elif joint:
        from run_joint_paper_comparisons import build
        net, frames=build(a.method,BASE)
    elif a.method=="repvit_m0_9":
        net, frames = Ladder(WEIGHTS/(a.method+".safetensors"),3,.65),8
    else:
        net, frames = Native(WEIGHTS/(a.method+".safetensors"),0,.65,a.method),8
    if clean and not current:
        clean_root=BASE/"hospital_clean501"
        hospital=(clean_root/"joint_paper_runs"/a.method/str(a.seed)/"hospital"/"locked.pt" if joint else
                  clean_root/f"native_{a.method}_s0_seed{a.seed}_lr0.00025_px160"/"locked.pt")
    if clean:
        net.load_state_dict(torch.load(hospital,map_location="cpu",weights_only=True))
        bestfile = hospital if a.protocol=="direct6" else out/"locked.pt"
        if joint and a.protocol=="adapt6":
            assert a.test, "Joint architectures retain their native microbatch training recipe"
            bestfile=BASE/"hospital_clean501"/"joint_paper_runs"/a.method/str(a.seed)/"ev9v"/"locked.pt"
    elif a.protocol=="native9":
        source=WORK/f"ev9v_init_{a.method}_{a.seed}.pt"
        net.load_state_dict(torch.load(source,map_location="cpu",weights_only=True))
        net.rep.reset_classifier(9)
        bestfile=out/"locked.pt"
    elif joint:
        bestfile=BASE/"joint_paper_runs"/a.method/str(a.seed)/"ev9v"/"locked.pt"
    else:
        bestfile=BASE/"ev9v_paired"/a.method/str(a.seed)/"locked.pt"
    if a.test:
        net.load_state_dict(torch.load(bestfile,map_location="cpu",weights_only=True))
    net.cuda()
    if a.protocol=="adapt6" and not a.test:
        source_data=BASE/"ev9v_five_view"
        rows=read(source_data/"cases.csv")
    else:
        source_data=DATA
        rows=read(source_data/("test_888.csv" if a.test else "development.csv"))
    data={}
    for part in ("test",) if a.test else ("train","val"):
        sub=[r for r in rows if r["split"]==part]
        expected=({"train":324,"val":107,"test":888} if a.protocol=="adapt6" else
                  {"train":3683,"val":567,"test":888})[part]
        assert len(sub)==expected and len({r["case"] for r in sub})==expected
        cases=[]
        for r in sub:
            y = int(r["label"])
            if a.protocol=="native9":
                native=int(r["native_label"]); assert VIEWS[native]==r["view"]
                target=native
            else:
                target=MAPPED.index(y) if y in MAPPED else 5
            seq=r["paths"].split(";")
            assert len(seq)>0
            if source_data==DATA:assert len(seq)==8
            cases.append((seq,target,[[-1,-1]]*len(seq)))
        data[part]=(sub,cases)
    def loader(part):
        return DataLoader(Cases(data[part][1],source_data,224 if joint else 160,8,part=="train"),
                          batch_size=1 if joint else 12,num_workers=3,collate_fn=pack,shuffle=part=="train",
                          persistent_workers=True,pin_memory=True)
    def forward(batch):
        x,y,_,mask=(q.cuda(non_blocking=True) for q in batch)
        with torch.autocast("cuda",dtype=torch.bfloat16,enabled=not current):
            if current:
                z,_=net.video(x,mask)
            elif joint:
                index=torch.arange(frames, device=x.device).minimum(mask.sum(1)[:,None]-1)
                x=x[torch.arange(len(x),device=x.device)[:,None],index].permute(0,2,1,3,4)
                z=net(x) if a.method=="omnimae" else (net(x,input_type="video") if a.method=="omnivore" else net(x,"video"))
            else:
                z,_,_=net(x,mask)
        z=z.float()
        if a.protocol!="native9":
            other=[i for i in range(20) if i not in MAPPED]
            z=torch.cat([z[:,list(MAPPED)],z[:,other].logsumexp(1,keepdim=True)],1)
        assert z.shape[1]==(9 if a.protocol=="native9" else 6)
        return z,y
    @torch.inference_mode()
    def measure(stream):
        net.eval(); ys=[]; pp=[]
        for b in stream:
            z,y=forward(b);ys.extend(y.tolist());pp.extend(z.softmax(1).tolist())
        p=np.asarray(pp); y=np.asarray(ys); pred=p.argmax(1)
        r=dict(acc=float((pred==y).mean()),targets=ys,probabilities=pp,nll=float(-np.log(np.maximum(p[np.arange(len(y)),y],1e-12)).mean()))
        if a.protocol!="native9":
            r.update(mapped_accuracy=float((pred[y<5]==y[y<5]).mean()),other_recall=float((pred[y==5]==5).mean()),
                     other_correct=int((pred[y==5]==5).sum()),other_total=int((y==5).sum()))
        return r
    if a.test:
        res=measure(loader("test"))
        res["case_ids"]=[r["case"] for r in data["test"][0]]
        res["official_views"]=[r["view"] for r in data["test"][0]]
        dump(out/"test.json",res)
        print("completed",a.protocol,a.method,a.seed,len(res["targets"]),round(res["acc"],4),flush=True)
        return
    num_classes=9 if a.protocol=="native9" else 6
    counts=np.bincount([r[1] for r in data["train"][1]],minlength=num_classes)
    weights=torch.as_tensor(counts**(-.35),dtype=torch.float32,device="cuda")
    train=loader("train");valid=loader("val")
    opt=torch.optim.AdamW(net.parameters(),lr=.00007,weight_decay=.02)
    trace=[];best=(-1.,-1e9)
    for epoch in range(1,9):
        net.train()
        for i,b in enumerate(train):
            opt.zero_grad(set_to_none=True)
            z,y=forward(b)
            F.cross_entropy(z,y,weight=weights).backward();opt.step()
            if i==0:print("training",a.method,a.seed,epoch,flush=True)
        val=measure(valid)
        key=(val["acc"],-val["nll"])
        trace.append(dict(epoch=epoch,acc=key[0],nll=-key[1]))
        if key>best:
            best=key;torch.save(net.state_dict(),out/"checkpoint.tmp");os.replace(out/"checkpoint.tmp",bestfile)
        dump(out/"validation.json",dict(seed=a.seed,method=a.method,protocol=a.protocol,epochs=8,
                                        train=len(data["train"][1]),val=len(data["val"][1]),best=best,history=trace))
        print(trace[-1],flush=True)


if __name__=="__main__":
    main()
