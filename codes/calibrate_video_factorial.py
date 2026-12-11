"""Fit a scalar temperature on independent video validation predictions for each locked model."""
import argparse
import json
from pathlib import Path
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score
import torch
from run_video_factorial import Clips,FrameEvidence,MASKS,evaluate,reference_bank,save_json


def calibrated(logp,t):
    z=logp/t
    return z-logsumexp(z,axis=1,keepdims=True)


def metrics(logp,y):
    prob=np.exp(logp)
    guess=prob.argmax(1)
    correct=guess==y
    conf=prob.max(1)
    bins=np.minimum((conf*10).astype(int),9)
    ece=sum(np.mean(bins==i)*abs(np.mean(correct[bins==i])-np.mean(conf[bins==i])) for i in set(bins))
    return dict(acc=float(correct.mean()),nll=float(-logp[np.arange(len(y)),y].mean()),
                brier=float(np.mean(np.sum((prob-np.eye(prob.shape[1])[y])**2,axis=1))),
                ece10=float(ece),correctness_auroc=float(roc_auc_score(correct,conf))
                if 0<correct.sum()<len(y) else None)


def main(folder,seed):
    load=lambda n:torch.load(folder/f"cache_{n}.pt",weights_only=True,map_location="cpu")
    valid=Clips(load("val"))
    bank=reference_bank(load("static"))
    for mask in MASKS:
        out=folder/f"calibration_{mask}.json"
        if out.exists():continue
        model=FrameEvidence(mask,seed).cuda()
        model.load_state_dict(torch.load(folder/f"head_{mask}.pt",map_location="cpu",weights_only=True))
        vr=evaluate(model,valid,bank,True)
        vy=np.array(vr["targets"])
        vlog=np.log(np.maximum(np.array(vr["probabilities"]),1e-30))
        def loss(logt):
            return -calibrated(vlog,np.exp(logt))[np.arange(len(vy)),vy].mean()
        t=float(np.exp(minimize_scalar(loss,bounds=(np.log(.1),np.log(10)),
                                       method="bounded").x))
        test=json.loads((folder/f"test_{mask}.json").read_text())
        assert not set(test["ids"])&set(valid.ids)
        y=np.array(test["targets"])
        lp=np.log(np.maximum(np.array(test["probabilities"]),1e-30))
        post=calibrated(lp,t)
        assert np.array_equal(lp.argmax(1),post.argmax(1))
        save_json(out,dict(seed=seed,mask=mask,validation_videos=len(vy),temperature=t,
                           test_videos=len(y),raw=metrics(lp,y),calibrated=metrics(post,y),
                           ids=test["ids"],top1_class=post.argmax(1).tolist(),
                           class_probabilities=np.exp(post).tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser(__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("seed",type=int)
    a=p.parse_args()
    main(a.output/str(a.seed),a.seed)
