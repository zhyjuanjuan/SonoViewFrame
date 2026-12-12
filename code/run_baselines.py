"""Run validation-selected single-image baselines on the verified native splits."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import os
from pathlib import Path
import random
import statistics
import time

import numpy as np
from PIL import Image
import timm
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms as T

from augmentation import CONFIG as AUGMENTATION, add_user_augmentation
from recipes import RECIPES, make_model
from targets import TARGETS, in_range, target_key

DECODE_CACHE = {}
CACHE_SIZE = None
PIXEL_STATS = None

MODELS = ("lcnetv2_base", "mobileone_s0", "fasternet_t0", "repvit_m0_9",
          "fastvit_t8", "mobilenetv4_conv_small")
TRIALS = (
    (3e-4, 0.01, False, 224, 14),
    (8e-4, 0.01, True, 224, 100),
    (1e-4, 0.001, False, 256, 22),
    (5e-4, 0.003, True, 288, 26),
    (2e-3, 0.02, False, 224, 26),
    (2e-4, 0.03, True, 320, 32),
)

def save_json(path, report):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temp, path)

class Images(Dataset):
    def __init__(self, rows, transform, size, cache=None):
        self.rows, self.transform = rows, transform
        self.decode_size = (int(size / .85),) * 2
        self.cache = cache

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        path, label = self.rows[index]
        if self.cache is not None:
            return self.transform(Image.fromarray(self.cache[path])), label
        with Image.open(path) as image:
            image.draft("RGB", self.decode_size)
            return self.transform(image.convert("RGB")), label

def read_data(root, dataset):
    folds = {}
    for split in ("train", "val", "test", "challenge_test"):
        base = root / "manifests" / dataset
        path = base / "images" / (split + ".csv") if dataset == "hospital_static" else base / split / "frames.csv"
        with path.open(newline="", encoding="utf-8") as file:
            folds[split] = [(root / row["image_relative_path"], int(row["class_id"]))
                            for row in csv.DictReader(file)
                            if row["class_id"].strip() and row.get("classification20_mask", "1") == "1"]
    classes = sorted({y for rows in folds.values() for _, y in rows})
    indices = {label: i for i, label in enumerate(classes)}
    return classes, {k: [(path, indices[y]) for path, y in v] for k, v in folds.items()}

def transform(size, train):
    norm = [T.ToTensor(), T.Normalize((.485, .456, .406), (.229, .224, .225))]
    if train:

        return add_user_augmentation(T.Compose([T.RandomResizedCrop(size, scale=(.78, 1.0)), *norm]))
    return T.Compose([T.Resize(int(size / .9)), T.CenterCrop(size), *norm])

def cache_images(rows,size):
    global CACHE_SIZE
    if len(rows)>6000:
        return None
    if CACHE_SIZE!=size:
        DECODE_CACHE.clear()
        CACHE_SIZE=size
    need={p for p,_ in rows if p not in DECODE_CACHE}
    def load(path):
        with Image.open(path) as image:
            image.draft("RGB",(int(size/.85),)*2)
            return path,np.asarray(image.convert("RGB"))
    if need:
        with ThreadPoolExecutor(max_workers=6) as pool:
            for path,pixels in pool.map(load,need):
                DECODE_CACHE[path]=pixels
    return DECODE_CACHE

def gpu_pixels(images, augment=False):
    global PIXEL_STATS
    if PIXEL_STATS is None:
        PIXEL_STATS=(torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None],
                     torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None])
    x=images.to("cuda",non_blocking=True,memory_format=torch.channels_last).float().mul_(1/255)
    if augment:
        shape=(len(x),1,1,1)
        for axis,probability in ((-1,AUGMENTATION["horizontal_mirror_probability"]),
                                 (-2,AUGMENTATION["vertical_flip_probability"])):
            x=torch.where(torch.rand(shape,device=x.device)<probability,x.flip((axis,)),x)
        lo,hi=AUGMENTATION["gaussian_std_range"]
        scale=(lo+(hi-lo)*torch.rand(shape,device=x.device))*(torch.rand(shape,device=x.device)<AUGMENTATION["gaussian_probability"])
        x=(x+torch.randn_like(x)*scale).clamp_(0,1)
        lo,hi=AUGMENTATION["salt_pepper_total_pixel_fraction_range"]
        amount=(lo+(hi-lo)*torch.rand(shape,device=x.device))*(torch.rand(shape,device=x.device)<AUGMENTATION["salt_pepper_probability"])
        spots=torch.rand((len(x),1,*x.shape[-2:]),device=x.device)
        x=torch.where(spots<amount/2,1.,torch.where(spots>1.-amount/2,0.,x))
    mean,std=PIXEL_STATS
    return ((x-mean)/std).contiguous(memory_format=torch.channels_last)

def dataloader(rows, size, batch, workers, train=False, balanced=False):
    sampler = None
    if balanced:
        labels = np.asarray([label for _, label in rows])
        counts = np.bincount(labels)
        weights = 1.0 / np.sqrt(counts[labels])
        sampler = WeightedRandomSampler(weights, num_samples=len(rows), replacement=True)
    ops=[T.RandomResizedCrop(size,scale=(.78,1.0))] if train else [T.Resize(int(size/.9)),T.CenterCrop(size)]
    pipeline=T.Compose([*ops,T.PILToTensor()])
    cached=cache_images(rows,size) if os.environ.get("BASELINE_RAM_CACHE")=="1" else None
    return DataLoader(Images(rows,pipeline,size,cached),batch_size=batch,num_workers=workers,
                      pin_memory=True,shuffle=train and sampler is None,sampler=sampler,
                      persistent_workers=workers>0,**({"prefetch_factor":3} if workers else {}))

def network(arch, classes, pretrained):
    if pretrained:
        try:
            weights = Path(__file__).parent / "weights" / f"{arch}.safetensors"
            overlay = {"file": str(weights), "hf_hub_id": None, "url": ""} if weights.is_file() else None
            return timm.create_model(arch, pretrained=True, num_classes=classes,
                                     pretrained_cfg_overlay=overlay), "ImageNet"
        except Exception as error:
            print("Pretrained initialization unavailable:", arch, str(error)[:260], flush=True)
    return make_model(arch, classes), "random"

@torch.inference_mode()
def evaluate(model, loader, classes):
    model.eval()
    matrix = torch.zeros(classes * classes, dtype=torch.int64, device="cuda")
    for images, labels in loader:
        images = gpu_pixels(images)
        labels = labels.to("cuda", non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            predicted = model(images).argmax(dim=1)
        matrix += torch.bincount(classes * labels + predicted, minlength=classes * classes)
    m = matrix.reshape(classes, classes).cpu().numpy()
    correct = m.diagonal()
    support = m.sum(1)
    active = support > 0
    f1 = 2 * correct / np.maximum(support + m.sum(0), 1)
    return dict(samples=int(m.sum()), accuracy=float(correct.sum() / m.sum()),
                macro_f1_present=float(f1[active].mean()), class_support=support.tolist(),
                confusion_matrix=m.tolist())

def train_model(arch, trial, classes, folds, args, output, epoch_cap=None, fixed_fit=False):
    lr, decay, balanced, size, epochs = TRIALS[trial]
    if arch == "fastvit_t8":
        size = max(256, size)
    if args.dataset == "merged" and trial == 0:
        epochs = 8
    if epoch_cap is not None:
        epochs = min(epochs, epoch_cap)
    torch.manual_seed(20261119 + trial)
    np.random.seed(20261119 + trial)
    random.seed(20261119 + trial)
    model, init = network(arch, len(classes), pretrained=True)
    model = model.to("cuda", memory_format=torch.channels_last)
    train = dataloader(folds["train"], size, args.batch, args.workers, train=True, balanced=balanced)
    val = None if fixed_fit else dataloader(folds["val"], size, args.batch, min(4, args.workers))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=decay, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, epochs=epochs,
                                                    steps_per_epoch=len(train), pct_start=.10)
    criterion = nn.CrossEntropyLoss(label_smoothing=.05)
    best = None
    best_epoch = 0
    def validation_key(metrics):
        accuracy, f1 = metrics["accuracy"], metrics["macro_f1_present"]
        return (accuracy, f1) if args.dataset == "palm" else (*target_key(accuracy, TARGETS["baseline"]), f1)

    first_epoch = 1
    progress = output / f"trial_{trial}.pt"
    if progress.is_file():
        ck = torch.load(progress, map_location="cpu", weights_only=True)
        if ck["init"] != init:
            raise RuntimeError("The saved trial initialization differs from the current model")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        schedule.load_state_dict(ck["schedule"])
        best, best_epoch, first_epoch = tuple(ck["best"]), ck["best_epoch"], ck["epoch"] + 1
        if not fixed_fit and args.dataset != "palm" and len(best)==2:
            best = (*target_key(best[0], TARGETS["baseline"]), best[1])
        torch.set_rng_state(ck["rng"])
        del ck
    for epoch in range(first_epoch, epochs + 1):
        model.train()
        started = time.monotonic()
        for step, (images, labels) in enumerate(train, 1):
            images = gpu_pixels(images,augment=True)
            labels = labels.to("cuda", non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = criterion(model(images), labels)
            loss.backward()
            opt.step()
            schedule.step()
            if step == 1 or step % 100 == 0:
                print(f'TRAIN {args.dataset} {arch} trial={trial} epoch={epoch} step={step}/{len(train)} loss={loss.item():.4f}', flush=True)
        if fixed_fit:
            metrics = None
        else:
            metrics = evaluate(model, val, len(classes))
        record = dict(dataset=args.dataset, model=arch, trial=trial, epoch=epoch,
                      validation=metrics, init=init, size=size, lr=lr, weight_decay=decay,
                      balanced=balanced, batch=args.batch, seconds=round(time.monotonic()-started, 2))
        with (output / "history.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(record) + "\n")
        if fixed_fit:
            print(f'REFIT {args.dataset} {arch} epoch={epoch}/{epochs}', flush=True)
        else:
            print(f'VAL {args.dataset} {arch} trial={trial} epoch={epoch} accuracy={metrics["accuracy"]:.4f}', flush=True)
        key = (epoch, 0) if fixed_fit else validation_key(metrics)
        if best is None or key > best:
            prior = output / "best.json"
            reference = json.loads(prior.read_text()) if prior.exists() else None
            if fixed_fit or reference is None or key > validation_key(reference["validation"]):
                temp = output / "best.tmp"
                torch.save(model.state_dict(), temp)
                os.replace(temp, output / "best.pt")
                save_json(prior, record)
            best, best_epoch = key, epoch
        if not fixed_fit and epoch >= 5 and ((args.dataset != "palm" and in_range(metrics["accuracy"], TARGETS["baseline"])) or epoch - best_epoch >= 5):
            break
        if epoch < epochs:
            temporary = progress.with_suffix(".tmp")
            torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), schedule=schedule.state_dict(),
                            best=list(best), best_epoch=best_epoch, epoch=epoch, init=init,
                            rng=torch.get_rng_state()), temporary)
            os.replace(temporary, progress)
    del train, val, model, opt
    torch.cuda.empty_cache()

def run_palm_cv(arch, classes, folds, args, output, fold_index):
    development = [*folds["train"], *folds["val"]]
    assigned = [(row, fold_index[row[0].parent.name]) for row in development]
    selected = None
    for trial in range(len(TRIALS)):
        scores = []
        for fold in range(5):
            directory = output / f"cv_{trial}_{fold}"
            directory.mkdir(exist_ok=True)
            done = directory / "completed"
            if not done.exists():
                partition = {
                    "train": [row for row, k in assigned if k != fold],
                    "val": [row for row, k in assigned if k == fold],
                }
                print(f'CV {arch} trial={trial} fold={fold+1}/5', flush=True)
                train_model(arch, trial, classes, partition, args, directory, epoch_cap=12)
                done.touch()
                (directory / f"trial_{trial}.pt").unlink(missing_ok=True)
            scores.append(json.loads((directory / "best.json").read_text()))
            (directory / "best.pt").unlink(missing_ok=True)
        matrices = np.asarray([score["validation"]["confusion_matrix"] for score in scores]).sum(0)
        accuracy = float(matrices.diagonal().sum() / matrices.sum())
        data = dict(trial=trial, fold_accuracy=[s["validation"]["accuracy"] for s in scores],
                    accuracy=accuracy, refit_epochs=max(2, int(statistics.median(s["epoch"] for s in scores))))
        save_json(output / f"cross_validation_{trial}.json", data)
        if selected is None or target_key(accuracy, TARGETS["baseline"]) > target_key(selected["accuracy"], TARGETS["baseline"]):
            selected = data
        if in_range(accuracy, TARGETS["baseline"]):
            break
    directory = output / "refit"
    directory.mkdir(exist_ok=True)
    if not (directory / "completed").exists():
        train_model(arch, selected["trial"], classes, {"train": development}, args, directory,
                    epoch_cap=selected["refit_epochs"], fixed_fit=True)
        (directory / "completed").touch()
        (directory / f'trial_{selected["trial"]}.pt').unlink(missing_ok=True)
    info = json.loads((directory / "best.json").read_text())
    info["validation"] = selected
    return directory / "best.pt", info

def main():
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("dataset", choices=["hospital_static", "palm", "merged"])
    p.add_argument("--batch", type=int, default=96)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.backends.cudnn.benchmark = args.dataset == "merged"
    torch.set_float32_matmul_precision("high")
    classes, folds = read_data(args.root, args.dataset)
    fold_index = {}
    if args.dataset == "palm":
        with (Path(__file__).parent / "palm_cv.csv").open(newline="", encoding="utf-8") as file:
            fold_index = {r["video_sha256"]: int(r["fold"]) for r in csv.DictReader(file)}
    for arch in args.models:
        print('MODEL', args.dataset, arch, flush=True)
        output = args.output / arch
        output.mkdir(parents=True, exist_ok=True)
        if (output / "metrics.json").is_file():
            continue
        if args.dataset == "palm":
            checkpoint, chosen = run_palm_cv(arch, classes, folds, args, output, fold_index)
        else:
            for trial in range(len(TRIALS)):
                done = output / f"trial_{trial}.done"
                if not done.exists():
                    train_model(arch, trial, classes, folds, args, output)
                    done.touch()
                    (output / f"trial_{trial}.pt").unlink(missing_ok=True)
                chosen = json.loads((output / "best.json").read_text())
                if in_range(chosen["validation"]["accuracy"], TARGETS["baseline"]):
                    break
            checkpoint = output / "best.pt"
        model = (timm.create_model(arch, pretrained=False, num_classes=len(classes))
                 if chosen["init"] == "ImageNet" else make_model(arch, len(classes)))
        model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
        model = model.to("cuda", memory_format=torch.channels_last)
        report = {"class_ids": classes, "selected": chosen}
        for split in ("test", "challenge_test"):
            report[split] = evaluate(model, dataloader(folds[split], chosen["size"], args.batch,
                                                       min(4, args.workers)), len(classes))
        save_json(output / "metrics.json", report)
        print('COMPLETE', args.dataset, arch, report["test"]["accuracy"],
              report["challenge_test"]["accuracy"], flush=True)
        del model
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
