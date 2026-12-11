"""Five mapped EV9V views plus Other. Train/validation use official source splits."""
from pathlib import Path
from collections import Counter
import argparse,random,json
import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.nn import functional as F
from run_unfrozen_video_ladder import Cases,Ladder,read,pack
from run_baselines import save_json

def main():
    arg=argparse.ArgumentParser(__doc__)
    for name in ("data","init","hospital","output"):arg.add_argument(name,type=Path)
    arg.add_argument("--seed",type=int,required=True)
    arg.add_argument("--lr",type=float,default=.00007)
    arg.add_argument("--epochs",type=int,default=8)
    arg.add_argument("--balance-power",type=float,default=.35)
    arg.add_argument("--final-test",action="store_true")
    arg.add_argument("--arch",default="repvit_m0_9");arg.add_argument("--native",action="store_true")
    a=arg.parse_args()
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    mapped=(2,3,4,5,6)
    cohorts={s:[] for s in ("train","val","test")}
    seen=set()
    for row in read(a.data/"cases.csv"):
        seq=row["paths"].split(";")
        assert row["case"] not in seen
        seen.add(row["case"])
        label=int(row["label"])
        assert row["split"]!="test" or label in mapped
        y=mapped.index(label) if label in mapped else len(mapped)
        cohorts[row["split"]].append((seq,y,[[-1,-1]]*len(seq)))
    assert len(cohorts["test"])==637
    if a.native:
        from run_native_image_video_baselines import Ladder as Native
        net=Native(a.init,0,.65,a.arch).cuda()
    else:
        net=Ladder(a.init,3,.65).cuda()
    net.load_state_dict(torch.load(a.hospital,weights_only=True))
    def loader(part,train=False):
        return DataLoader(Cases(cohorts[part],a.data,160,8,train),batch_size=12,num_workers=4,
                          collate_fn=pack,shuffle=train,persistent_workers=True,pin_memory=True)
    def get(batch):
        x,y,r,m=(z.cuda() for z in batch)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,_,_=net(x,m)
        z=z.float()
        other=[j for j in range(20) if j not in mapped]
        foreign=torch.logsumexp(z[:,other],1,keepdim=True)
        return torch.cat((z[:,list(mapped)],foreign),1),y
    @torch.inference_mode()
    def evalset(data):
        net.eval();ys=[];pp=[]
        for b in data:
            z,y=get(b);ys.append(y);pp.append(z.softmax(1))
        y=torch.cat(ys);p=torch.cat(pp)
        nll=-p[torch.arange(len(y),device=y.device),y].clamp_min(1e-8).log().mean().item()
        pred=p.argmax(1)
        return dict(acc=float((pred==y).float().mean()),nll=nll,targets=y.tolist(),predictions=pred.tolist(),probabilities=p.tolist())
    if a.final_test:
        net.load_state_dict(torch.load(a.output/"locked.pt",weights_only=True))
        final=evalset(loader("test"))
        save_json(a.output/"test.json",final);return
    counts=Counter(i[1] for i in cohorts["train"])
    w=torch.tensor([max(counts[i],1)**(-a.balance_power) for i in range(6)],device="cuda")
    train=loader("train",True);val=loader("val")
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    best=(-1.,-1.);trace=[]
    for epoch in range(1,a.epochs+1):
        net.train()
        for batch in train:
            opt.zero_grad(set_to_none=True); z,y=get(batch)
            F.cross_entropy(z,y,weight=w).backward();opt.step()
        r=evalset(val);point=(r["acc"],-r["nll"])
        trace.append(dict(epoch=epoch,acc=r["acc"],nll=r["nll"]))
        if point>best:
            best=point;torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},a.output/"locked.pt")
        save_json(a.output/"validation.json",dict(seed=a.seed,best=best,history=trace,splits={k:len(v) for k,v in cohorts.items()}))
        print(trace[-1],flush=True)

if __name__=="__main__":main()



