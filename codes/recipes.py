from pathlib import Path
ROOT=Path(__file__).resolve().parent
RECIPES={
 'mobileone_s0':dict(epochs=300,lr=.1,reference_batch=256,opt='sgd',wd=1e-4,warmup=0,ema=.9995,size=224,mixup=0.,cutmix=0.,aa=None,reprob=0.,color_jitter=0.,amp=True),
 'mobilenetv4_conv_small':dict(epochs=9600,lr=.002,reference_batch=4096,opt='adamw',wd=.01,warmup=5,ema=.9999,size=224,mixup=0.,cutmix=0.,aa=None,reprob=0.,color_jitter=0.,amp=True),
 'repvit_m0_9':dict(epochs=300,lr=.001,reference_batch=512,opt='adamw',wd=.025,warmup=5,ema=.99996,size=224,mixup=.8,cutmix=1.,aa='rand-m9-mstd0.5-inc1',reprob=.25,color_jitter=.4,amp=True),
 'fasternet_t0':dict(epochs=300,lr=.004,reference_batch=4096,opt='adamw',wd=.005,warmup=20,ema=0.,size=224,mixup=.05,cutmix=1.,aa=None,reprob=0.,color_jitter=0.,amp=True),
 'lcnetv2_base':dict(epochs=480,lr=.8,reference_batch=500,opt='sgd',wd=4e-5,warmup=5,ema=0.,size=224,mixup=0.,cutmix=0.,aa=None,reprob=0.,color_jitter=0.,amp=False),
 'fastvit_t8':dict(epochs=300,lr=.001,reference_batch=1024,opt='adamw',wd=.05,warmup=5,ema=.9995,size=256,mixup=.2,cutmix=1.,aa='rand-m9-mstd0.5-inc1',reprob=.25,color_jitter=.4,amp=True),
}

def make_model(name,n):
    import timm
    if name=='mobileone_s0':
        from mobileone_official import mobileone
        return mobileone(num_classes=n,variant='s0',inference_mode=False)
    return timm.create_model(name,pretrained=False,num_classes=n,**({'drop_rate':.3} if name=='mobilenetv4_conv_small' else {}))


ADAPTATIONS=[
 'Project training augmentation uses horizontal and vertical flips, Gaussian noise, and salt-and-pepper noise.',
 'Paper-recipe transfer to ultrasound, not exact ImageNet reproduction.',
 'Dataset, class head, fixed split, local batch size and scaled learning rate changed.',
 'Equal class loss weights; no class-balanced sampler, no sample-count filtering, no drop_last.',
 'timm/PyTorch implementations for all models except official Apple MobileOne training branches.',
 'RepViT: no ImageNet teacher distillation or repeated-augmentation sampler; not a strict original-recipe reproduction.',
 'PP-LCNetV2: PyTorch port; batch-level multiscale instead of exact Paddle MultiScaleSampler batch scaling.',
 'Single-GPU cosine/warmup implementation; augmentation/RNG and parameter decay grouping may differ from original framework.',
 'Validation loss selects checkpoints. Test and special_test never used for hyperparameter selection.',
]
