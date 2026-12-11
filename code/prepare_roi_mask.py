"""Mask the outside of the hospital ROI while preserving the original canvas."""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from shutil import copyfile

from PIL import Image



WINDOWS = {(1920, 1080): (556, 146, 1504, 857), (800, 600): (124, 62, 784, 557)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    source, output = args.source.resolve(), args.output.resolve()
    if source == output or output.is_relative_to(source) or source.is_relative_to(output):
        parser.error("Input and output must be separate directories.")
    with (source / "frames.csv").open(encoding="utf-8-sig", newline="") as handle:
        paths = [Path(row["image_relative_path"]) for row in csv.DictReader(handle)]
    if len(paths) != 22219 or len(set(paths)) != len(paths):
        raise ValueError("Expected the locked manifest with 22,219 unique frames.")
    if any(path.is_absolute() or ".." in path.parts for path in paths):
        raise ValueError("Frame paths must be relative to the dataset.")

    def process(path):
        with Image.open(source / path) as frame:
            box = WINDOWS[frame.size]
            roi = frame.crop(box).convert("RGB")
            masked = Image.new("RGB", frame.size)
            masked.paste(roi, box[:2])
            target = output / path
            target.parent.mkdir(parents=True, exist_ok=True)
            masked.save(target, format="JPEG", quality=95)
            return frame.size

    counts = {}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i, size in enumerate(pool.map(process, paths), 1):
            key = "x".join(map(str, size))
            counts[key] = counts.get(key, 0) + 1
            if i % 2000 == 0:
                print(i, flush=True)
    assert sum(1 for _ in (output / "frames").rglob("*.jpg")) == len(paths)
    for name in ("frames.csv", "videos.csv"):
        copyfile(source / name, output / name)
    (output / "mask_protocol.json").write_text(json.dumps({
        "frame_counts": counts, "windows_xyxy": {"x".join(map(str, k)): v for k, v in WINDOWS.items()},
        "jpeg_quality": 95, "outside_fill_rgb": [0, 0, 0], "preserve_canvas_size": True,
    }, indent=2), encoding="utf-8")
    print(counts)


if __name__ == "__main__":
    main()
