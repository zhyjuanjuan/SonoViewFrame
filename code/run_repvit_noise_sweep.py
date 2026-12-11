"""Pixel-domain corruption stress test on the locked hospital-video cohort."""
import os
import argparse
import json
from pathlib import Path
import numpy as np
import torch
from train import Network, clinical_sources, loader
from run_native_image_video_baselines import Ladder

p=argparse.ArgumentParser()
p.add_argument("model",choices=("repvit_m0_9","fasternet_t0","mobilenetv4_conv_small"))
p.add_argument("seed",type=int)
a=p.parse_args()
torch.set_num_threads(1)
root=Path(__file__).resolve().parent
data=Path(os.environ.get("MIDL_DATA_ROOT", "data/native_video_datasets"))
cases,ids,_,_=clinical_sources(data,root,"test")
assert len(ids)==91
weights=root/"weights"/f"{a.model}.safetensors"
ours=a.model=="repvit_m0_9"
if ours:
    net=Network(weights,"111",a.seed,a.model,"01")
    checkpoint=root/"lr_0.00025"/str(a.seed)/"11101"/"selected.pt"
else:
    net=Ladder(weights,0,.65,a.model)
    checkpoint=root/f"native_{a.model}_s0_seed{a.seed}_lr0.00025_px160"/"locked.pt"
net.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
net.cuda().eval()
std=torch.tensor((.229,.224,.225),device="cuda").view(1,1,3,1,1)
mean=torch.tensor((.485,.456,.406),device="cuda").view_as(std)
levels={"Gaussian":(.02,.04,.06,.08,.10),"Shot":(120,80,50,30,18),"Impulse":(.01,.025,.05,.08,.12)}
def corrupt(x,kind,level,index):
    g=torch.Generator(device=x.device).manual_seed(2827+index)
    if kind=="Gaussian":
        unit=torch.randn(x.shape,device=x.device,generator=g)
        return (x+levels[kind][level-1]*unit).clamp(0,1)
    if kind=="Shot":
        peak=levels[kind][level-1]
        return (torch.poisson(x*peak,generator=g)/peak).clamp(0,1)
    probability=levels[kind][level-1]
    u=torch.rand((*x.shape[:2],1,*x.shape[-2:]),generator=g,device=x.device)
    return torch.where(u<probability/2,0.,torch.where(u>1-probability/2,1.,x))
conditions=[("Clean",0)]+[(k,s) for k in levels for s in range(1,6)]
pred={f"{k}/{s}":[] for k,s in conditions}
targets=[]
out=root/"noise"
out.mkdir(exist_ok=True)
with torch.inference_mode():
    for idx,(x,y,_,valid) in enumerate(loader(cases,data,0,False,8,1,2)):
        x,valid=x.cuda(),valid.cuda()
        pixels=(x*std+mean).clamp(0,1)
        targets.append(int(y[0]))
        demo=[]
        for kind,level in conditions:
            z=x if kind=="Clean" else (corrupt(pixels,kind,level,idx)-mean)/std
            with torch.autocast("cuda",dtype=torch.bfloat16):
                logits=(net.video(z,valid) if ours else net(z,valid,False))[0]
            pred[f"{kind}/{level}"].append(int(logits.argmax(1)[0]))
            if idx==0 and ours and a.seed==20261222:
                frame=int(valid[0].sum())//2
                demo.append(((z*std+mean).clamp(0,1)[0,frame].permute(1,2,0).cpu().numpy()*255).astype(np.uint8))
        if demo:np.savez_compressed(out/"example.npz",images=np.stack(demo),conditions=np.array([f"{k}/{s}" for k,s in conditions]))
    report=dict(model=a.model,seed=a.seed,ids=ids,targets=targets,predictions=pred,levels=levels,eval_frames=8)
    (out/f"{a.model}_{a.seed}.json").write_text(json.dumps(report))
print(a.model,a.seed,"complete",flush=True)
