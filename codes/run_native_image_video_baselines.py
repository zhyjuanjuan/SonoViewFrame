"""Unfrozen RepViT video ladder. Configure on Hospital validation before opening test."""
import argparse,csv,json,random
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import timm,torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset,DataLoader
from run_baselines import transform,save_json

def read(path):
    with path.open(encoding="utf-8-sig") as f:return list(csv.DictReader(f))
class Cases(Dataset):
    def __init__(self, samples, base, size, frames, train):
        self.samples,self.base,self.frames,self.train=samples,base,frames,train
        self.prep=transform(size,False)
        self.size=size
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        paths,y,ratings=self.samples[i]
        n=len(paths)
        count=min(n,self.frames) if self.frames else n
        if self.train:
            bins=np.array_split(np.arange(n),count)
            idx=[int(random.choice(b)) for b in bins]
        else:idx=np.linspace(0,n-1,count).round().astype(int).tolist()
        images=[]
        for j in idx:
            with Image.open(self.base/paths[j]) as im:
                im.draft("RGB",(int(self.size/.85),)*2)
                images.append(self.prep(im.convert("RGB")))
        return torch.stack(images),torch.tensor(y),torch.tensor([ratings[j] for j in idx])
def pack(batch):
    length=max(len(x) for x,y,r in batch)
    x,y,r=zip(*batch)
    return (torch.stack([F.pad(v,(0,0,0,0,0,0,0,length-len(v))) for v in x]),
            torch.stack(y),torch.stack([F.pad(v,(0,0,0,length-len(v)),value=-1) for v in r]),
            torch.arange(length)[None,:]<torch.tensor([len(v) for v in x])[:,None])
def splits(data, manifests, test):
    result={};seen=set()
    for part in ("train","val","test") if test else ("train","val"):
        groups=defaultdict(dict); ratings={}
        target={r["video_sha256"]:int(r["class_id"]) for r in read(manifests/"video_test.csv")} if part=="test" else None
        for source in (("test","challenge_test") if part=="test" else (part,)):
            folder=data/"manifests"/"merged"/source
            for r in read(folder/"frames.csv"):
                if target is None or r["video_sha256"] in target:
                    groups[r["video_sha256"]][int(r["frame_index"])]=r
            if (folder/"scores_stride20.csv").exists():
                for r in read(folder/"scores_stride20.csv"):
                    ratings[r["video_sha256"],int(r["frame_index"])]=[int(r[f"{d}_score_0_4"]) if r.get(f"{d}_mask")=="1" else -1 for d in ("quality","structure")]
        cases=[]
        for vid,records in sorted(groups.items()):
            labels={int(r["class_id"]) for r in records.values()}
            if part!="test" and len(labels)!=1:continue
            assert vid not in seen
            seen.add(vid)
            idx=sorted(records)
            cases.append(([records[j]["image_relative_path"] for j in idx],target[vid] if target else next(iter(labels)),
                          [ratings.get((vid,j),[-1,-1]) for j in idx]))
        if target is not None:assert len(cases)==len(target)==91
        result[part]=cases
    return result
class Ladder(nn.Module):
    def __init__(self,init,stage,quality_mix,arch):
        super().__init__();self.stage=stage;self.quality_mix=quality_mix
        overlay={"file":str(init),"hf_hub_id":None,"url":""}
        self.rep=timm.create_model(arch,pretrained=True,num_classes=20,pretrained_cfg_overlay=overlay)
        if stage>=2:
            self.grid=nn.Sequential(nn.Linear(384*4,96),nn.LayerNorm(96),nn.GELU())
            self.score=nn.Linear(96,10)
        if stage>=3:
            self.gate=nn.Sequential(nn.Linear(7,24),nn.GELU(),nn.Linear(24,1))
    def forward(self,x,m,still=False):
        visible=x[m]
        if self.training:
            f=self.rep.forward_features(visible)
        else:
            f=torch.cat([self.rep.forward_features(part) for part in visible.split(48)],0)
        z=self.rep.forward_head(f).float()
        p=z.new_zeros((*m.shape,z.shape[-1]));p[m]=z
        avg=p.sum(1)/m.sum(1,keepdim=True)
        if self.stage<2 or still:return avg,None,None
        h=self.grid(F.adaptive_avg_pool2d(f,2).flatten(1)).float()
        ordinal=h.new_zeros((*m.shape,2,5));ordinal[m]=self.score(h).reshape(-1,2,5).float()
        quality=(ordinal.softmax(-1)*torch.linspace(0,1,5,device=x.device)).sum(-1)

        units=h.new_zeros((*m.shape,96));units[m]=F.normalize(h,dim=-1)
        n=m.sum(1,keepdim=True)
        repeat=(units*units.sum(1,keepdim=True)).sum(-1)/n
        w=(2*quality.detach().amin(-1)-repeat).masked_fill(~m,-torch.inf).softmax(1)
        pooled=(p*w[...,None]).sum(1)
        fused=(1-self.quality_mix)*avg+self.quality_mix*pooled
        if self.stage<3:return fused,ordinal,None
        index=w.argmax(1)
        anchor=p[torch.arange(len(index),device=x.device),index]
        common=fused.softmax(-1)
        alternate=anchor.softmax(-1)
        margin=lambda prob:prob.topk(2,dim=1).values.diff(dim=1).abs()
        disagreement=(common-alternate).abs().sum(1,keepdim=True)
        score=(quality.detach()*m[...,None]).sum(1)/n
        features=torch.cat((margin(common),margin(alternate),disagreement,score,
                            common.max(1,keepdim=True).values,alternate.max(1,keepdim=True).values),1)
        g=self.gate(features.detach()).float().sigmoid()
        prediction=(1-g)*fused+g*anchor
        return prediction,ordinal,(g.squeeze(1),fused,anchor)
def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument("data",type=Path);ap.add_argument("manifests",type=Path);ap.add_argument("init",type=Path)
    ap.add_argument("--stage",type=int,choices=range(4),required=True);ap.add_argument("--seed",type=int,required=True)
    ap.add_argument("--lr",type=float,default=.00025);ap.add_argument("--size",type=int,default=160)
    ap.add_argument("--epochs",type=int,default=100);ap.add_argument("--test",action="store_true")
    ap.add_argument("--static-weight",type=float,default=.5);ap.add_argument("--quality-mix",type=float,default=.65)
    ap.add_argument("--arch",required=True)
    a=ap.parse_args()
    torch.manual_seed(a.seed);random.seed(a.seed);np.random.seed(a.seed)
    torch.backends.cudnn.benchmark=False
    key=f"native_{a.arch}_s{a.stage}_seed{a.seed}_lr{a.lr:g}_px{a.size}"
    if (a.static_weight,a.quality_mix)!=(.5,.65):key+=f"_iw{a.static_weight:g}_qm{a.quality_mix:g}"
    out=a.manifests/key;out.mkdir(exist_ok=True)
    v=splits(a.data,a.manifests,a.test)
    static={part:[([r["image_relative_path"]],int(r["class_id"]),[[-1,-1]]) for r in read(
        a.manifests/"static_test.csv" if part=="test" else a.data/f"manifests/hospital_static/images/{part}.csv") if r["classification20_mask"]=="1"]
        for part in v}
    for part in v:print(part,len(v[part]),len(static[part]),flush=True)
    if a.test:assert len(static["test"])==415
    def load(samples,train=False,frames=8,batch=8):
        return DataLoader(Cases(samples,a.data,a.size,frames,train),batch_size=batch,shuffle=train,
                          collate_fn=pack,num_workers=4,persistent_workers=True,pin_memory=True)
    net=Ladder(a.init,a.stage,a.quality_mix,a.arch).cuda()
    assert all(x.requires_grad for x in net.parameters())
    opt=torch.optim.AdamW(net.parameters(),lr=a.lr,weight_decay=.02)
    def forward(batch,still=False):
        x,y,s,m=(v.cuda(non_blocking=True) for v in batch)
        with torch.autocast("cuda",dtype=torch.bfloat16):
            z,score,aux=net(x,m,still)
        loss=F.cross_entropy(z,y)
        if score is not None and (s>=0).any():
            mask=(s>=0)&m[...,None]
            loss=loss+.4*F.cross_entropy(score[mask],s[mask].long())
        if aux is not None:
            g,left,right=aux
            l=F.cross_entropy(left.detach(),y,reduction="none")
            r=F.cross_entropy(right.detach(),y,reduction="none")
            loss=loss+.15*F.binary_cross_entropy(g,(2*(l-r)).sigmoid())
        return loss,z,y
    @torch.inference_mode()
    def measure(loader,still=False):
        net.eval()
        yy=[];pred=[]; pp=[]
        for batch in loader:
            _,z,y=forward(batch,still)
            yy.extend(y.tolist());pred.extend(z.argmax(1).tolist());pp.extend(z.softmax(1).tolist())
        return dict(acc=float(np.mean(np.equal(yy,pred))),targets=yy,predictions=pred,probabilities=pp)
    if a.test:
        net.load_state_dict(torch.load(out/"locked.pt",weights_only=True))
        result={"video":measure(load(v["test"],frames=0,batch=1)),
                "video_uniform8":measure(load(v["test"],frames=8))}
        if a.stage>=1:result["static"]=measure(load(static["test"],frames=1,batch=64),True)
        palm=defaultdict(list)
        for r in read(a.data/"manifests/palm/test_corrected/frames.csv"):
            palm[r["video_sha256"]].append(r)
        direct=[]
        for key, records in sorted(palm.items()):
            records.sort(key=lambda r:int(r["frame_index"]))
            ys={int(r["class_id"]) for r in records}
            assert len(ys)==1
            direct.append(([r["image_relative_path"] for r in records],next(iter(ys)),[[-1,-1]]*len(records)))
        result["handheld_direct_video"]=measure(load(direct,frames=0,batch=1))
        save_json(out/"test.json",result);return
    train=load(v["train"],True)
    image=load(static["train"],True,1,32) if a.stage>=1 else None
    val=load(v["val"])
    image_val=load(static["val"],frames=1,batch=64) if a.stage>=1 else None
    best=(-1,-1);audit=[]
    for epoch in range(a.epochs):
        net.train()
        image_iterator=iter(image) if image else None
        for batch in train:
            opt.zero_grad(set_to_none=True)
            loss,_,_=forward(batch)
            if image_iterator:
                extra=next(image_iterator,None)
                if extra is not None:
                    iloss,_,_=forward(extra,True)
                    loss=(1-a.static_weight)*loss+a.static_weight*iloss
            loss.backward();opt.step()
        video=measure(val)
        static_validation=measure(image_val,True) if image_val else {}
        point=(video["acc"],static_validation.get("acc",0))
        if point>best:
            best=point;torch.save({k:v.detach().cpu() for k,v in net.state_dict().items()},out/"locked.pt")
        audit.append(dict(epoch=epoch+1,video_acc=point[0],static_acc=point[1]))
        save_json(out/"validation.json",dict(stage=a.stage,seed=a.seed,lr=a.lr,size=a.size,best=best,epochs=audit))
        print(audit[-1],flush=True)
if __name__=="__main__":main()




