"""Create the handheld review payload without automatically saving a frame."""
import torch

def handheld_output(logits, ordinal, *, temperature=1.0, frame_ids=None, class_ids=None, min_full_probability=0.0):
    if logits.ndim!=1 or ordinal.ndim!=3 or ordinal.shape[0]==0 or ordinal.shape[1:]!=(2,5):
        raise ValueError("Expected one video logit vector and T × 2 × 5 frame logits")
    if not torch.isfinite(logits).all() or not torch.isfinite(ordinal).all() or not temperature>0:
        raise ValueError("Scores and positive temperature must be valid")
    if not 0<=min_full_probability<=1:
        raise ValueError("Minimum full-score probability must be in [0,1]")
    p=(logits/temperature).softmax(0)
    ratings=ordinal.softmax(-1)
    levels=torch.arange(1,6,device=ordinal.device,dtype=ratings.dtype)
    estimated=(ratings*levels).sum(-1)
    grade=ratings.argmax(-1)+1
    ids=list(range(len(grade))) if frame_ids is None else list(frame_ids)
    cls=list(range(len(p))) if class_ids is None else list(class_ids)
    if len(ids)!=len(grade) or len(cls)!=len(p):
        raise ValueError("Frame and class IDs must align with model outputs")
    full_support=ratings[...,4].amin(-1)
    candidates=(grade==5).all(1)&(full_support>=min_full_probability)
    # Prioritize clinically usable candidates. Keep the selected frame visible for review on failure.
    best=max(range(len(grade)),key=lambda i:(bool(candidates[i]),float(estimated[i].min()),
                                              float(estimated[i].mean()),-i))
    k=int(p.argmax())
    frames=[dict(frame_id=ids[i],quality=int(grade[i,0]),structure=int(grade[i,1]),
                 expected_quality=float(estimated[i,0]),expected_structure=float(estimated[i,1]), full_score_support=float(full_support[i]))
            for i in range(len(ids))]
    return dict(predicted_class=cls[k],classification_confidence=float(p[k]),
                class_probabilities={str(label):float(p[i]) for i,label in enumerate(cls)},
                frames=frames,recommended_frame=frames[best],recommended_position=best,
                full_score_rule_met=bool(candidates[best]),
                action="review_to_confirm" if candidates[best] else "rescan",
                auto_save=False)


