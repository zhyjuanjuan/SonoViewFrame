"""Training-only augmentation before normalization."""
import torch
from torchvision import transforms as T

CONFIG={
 'horizontal_mirror_probability':.5,
 'vertical_flip_probability':.5,
 'gaussian_probability':.2,
 'gaussian_std_range':[.01,.05],
 'salt_pepper_probability':.2,
 'salt_pepper_total_pixel_fraction_range':[.005,.02],
 'salt_to_pepper_ratio':.5,
 'apply_to':'train only; before Normalize; original files never modified',
 'horizontal_flip_is_mirror':True,
 'stacking':'independent probabilities; both noises may occur on one image',
}

class GaussianNoise:
    def __call__(self,x):
        if torch.rand(()) < CONFIG['gaussian_probability']:
            lo,hi=CONFIG['gaussian_std_range'];std=lo+(hi-lo)*torch.rand(()).item()
            return (x+torch.randn_like(x)*std).clamp(0,1)
        return x

class SaltPepperNoise:
    def __call__(self,x):
        if torch.rand(()) < CONFIG['salt_pepper_probability']:
            lo,hi=CONFIG['salt_pepper_total_pixel_fraction_range'];fraction=lo+(hi-lo)*torch.rand(()).item()
            mask=torch.rand((1,x.shape[-2],x.shape[-1]),device=x.device)
            return torch.where(mask<fraction/2,torch.ones_like(x),torch.where(mask>1-fraction/2,torch.zeros_like(x),x))
        return x

def add_user_augmentation(tf):
    ops=list(tf.transforms)

    if not any(isinstance(op,T.RandomHorizontalFlip) for op in ops):
        ops.insert(0,T.RandomHorizontalFlip(CONFIG['horizontal_mirror_probability']))
    index=next(i for i,op in enumerate(ops) if isinstance(op,T.Normalize))
    ops[index:index]=[T.RandomVerticalFlip(CONFIG['vertical_flip_probability']),GaussianNoise(),SaltPepperNoise()]
    return T.Compose(ops)
