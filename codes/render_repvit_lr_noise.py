"""Render the paired learning-rate sweep and pixel-corruption experiment."""
import argparse,csv,json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser()
p.add_argument("records",type=Path)
p.add_argument("output",type=Path)
p.add_argument('--rates', nargs=3, default=('0.0002','0.00025','0.0005'))
a=p.parse_args()
a.output.mkdir(exist_ok=True,parents=True)
seeds=(20261222,20261223,20261224)
rates=tuple(a.rates)
names={"repvit_m0_9":"RepViT Full","fasternet_t0":"FasterNet-T0","mobilenetv4_conv_small":"MobileNetV4 Conv-Small"}
ink="#263138"
palette=("#659180","#B28476","#8198AD")
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink,"pdf.fonttype":42})
def load(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def save(fig, name):
    for ext in ("png","pdf"):
        fig.savefig(a.output/f"{name}.{ext}",dpi=330,bbox_inches="tight",pad_inches=.16,facecolor="white")
    plt.close(fig)
def decorate(ax,title):
    ax.set_title(title,loc="left",weight="bold",color=ink)
    ax.spines[["top","right"]].set_visible(False)
    ax.grid(axis="y",color="#E7E3DE")
    ax.set_axisbelow(True)

fig,axes=plt.subplots(2,3,figsize=(13,7),layout="constrained")
summary=[]
for i,rate in enumerate(rates):
    for name,mask,color in (("Full","11101",palette[0]),("Bare","00000",palette[1])):
        dirs=[a.records/f"lr_{rate}"/str(seed)/mask for seed in seeds]
        histories=[load(d/"fit.json")["history"] for d in dirs]
        assert all(len(h)==10 for h in histories)
        epoch=[e["epoch"] for e in histories[0]]
        for j,key in enumerate(("acc","nll")):
            ax=axes[j,i]
            v=np.array([[e[key] for e in h] for h in histories])*(100 if j==0 else 1)
            mean,sd=v.mean(0),v.std(0,ddof=1)
            for line in v:
                ax.plot(epoch,line,color=color,alpha=.24,lw=.8)
            ax.fill_between(epoch,mean-sd,mean+sd,color=color,alpha=.14)
            ax.plot(epoch,mean,color=color,label=name,lw=2)
            ax.set_xlabel("Epoch")
            if i==0:ax.set_ylabel(("Validation ACC (%) ↑","Validation NLL ↓")[j])
            decorate(ax,f"LR {rate}" if j==0 else f"Validation NLL · LR {rate}")
        for seed,d in zip(seeds,dirs):
            result=load(d/"test.json")
            assert len(result["targets"])==91
            summary.append([rate,name,seed,100*result["acc"],result["nll"]])
    if i==0:axes[0,i].legend(frameon=False)
fig.suptitle("Learning rate and training-seed sensitivity",weight="bold",fontsize=16)
save(fig,"01_learning_rate_and_seed_curves")
with (a.output/"learning_rate_test_by_seed.csv").open("w",encoding="utf-8-sig",newline="") as f:
    csv.writer(f).writerows([["LR","Model","Seed","Test ACC (%) ↑","NLL ↓"],*summary])

types=("Gaussian","Shot","Impulse")
example_path=a.records/"noise/example.npz"
if example_path.is_file():
    with np.load(example_path) as example:
        pictures=dict(zip(example["conditions"],example["images"]))
    fig,axes=plt.subplots(3,6,figsize=(12.5,6.75),layout="constrained")
    for j,kind in enumerate(types):
        for severity,ax in enumerate(axes[j]):
            ax.imshow(pictures[f"{kind}/{severity}" if severity else "Clean/0"])
            ax.set_xticks([]);ax.set_yticks([])
            for spine in ax.spines.values():spine.set_visible(False)
            if severity==0:ax.set_ylabel(kind,fontsize=12,weight="bold")
            if j==0:ax.set_title("Clean" if severity==0 else f"Severity {severity}",fontsize=11)
    fig.suptitle("Pixel-domain corruption examples",weight="bold",fontsize=16)
    save(fig,"02_noise_severity_examples")

fig,axes=plt.subplots(1,3,figsize=(13,4.1),layout="constrained",sharey=True)
rows=[]
reference=None
for (model,label),color in zip(names.items(),palette):
    docs=[load(a.records/"noise"/f"{model}_{seed}.json") for seed in seeds]
    if reference is None:reference=(docs[0]["ids"],docs[0]["targets"])
    assert len(reference[0])==91 and all((d["ids"],d["targets"])==reference and d["eval_frames"]==8 for d in docs)
    for ax,kind in zip(axes,types):
        cond=["Clean/0",*[f"{kind}/{n}" for n in range(1,6)]]
        v=[]
        for seed,doc in zip(seeds,docs):
            scores=[100*np.equal(doc["predictions"][k],doc["targets"]).mean() for k in cond]
            v.append(scores)
            rows.extend([label,kind,i,seed,val,scores[0]-val] for i,val in enumerate(scores))
        v=np.asarray(v);avg=v.mean(0);sd=v.std(0,ddof=1)
        ax.errorbar(range(6),avg,yerr=sd,marker="o",capsize=3,color=color,label=label,lw=1.65)
        ax.set_xticks(range(6),["Clean","1","2","3","4","5"])
        ax.set_xlabel("Severity")
        decorate(ax,kind)
axes[0].set_ylabel("Hospital test ACC (%) ↑")
axes[-1].legend(frameon=False,fontsize=8)
fig.suptitle("Model robustness under matched pixel corruptions",weight="bold",fontsize=16)
save(fig,"03_matched_noise_robustness")
with (a.output/"noise_accuracy_by_seed.csv").open("w",encoding="utf-8-sig",newline="") as f:
    csv.writer(f).writerows([["Model","Noise","Severity","Seed","ACC (%) ↑","Drop from clean (pp) ↓"],*rows])

from PIL import Image
parts=("01_learning_rate_and_seed_curves","02_noise_severity_examples","03_matched_noise_robustness")
panels=[]
for name in parts:
    image_path=a.output/f"{name}.png"
    if not image_path.is_file():
        continue
    with Image.open(image_path) as fp:
        panel=fp.convert("RGB")
        width=3400
        panel=panel.resize((width,round(panel.height*width/panel.width)),Image.Resampling.LANCZOS)
        panels.append(panel)
pad=40
group=Image.new("RGB",(3400+pad*2,sum(p.height for p in panels)+pad*4),"white")
top=pad
for panel in panels:
    group.paste(panel,(pad,top))
    top+=panel.height+pad
group.save(a.output/"RepViT_lr_seed_noise_group.png",dpi=(320,320))


