"""
Optional helper:
Put all original images in raw/images and YOLO txt labels in raw/labels,
then run this script to split them into train/val/test.

Default ratio: 70% / 20% / 10%.
"""
from pathlib import Path
import random
import shutil

ROOT = Path(__file__).resolve().parent
RAW_IMAGES = ROOT / "raw/images"
RAW_LABELS = ROOT / "raw/labels"
OUT = ROOT / "datasets/solar_crack"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SEED = 42

def copy_pair(img, split):
    dst_img = OUT / "images" / split / img.name
    dst_lbl = OUT / "labels" / split / f"{img.stem}.txt"
    src_lbl = RAW_LABELS / f"{img.stem}.txt"
    if not src_lbl.exists():
        print(f"Skip (missing label): {img.name}")
        return False
    shutil.copy2(img, dst_img)
    shutil.copy2(src_lbl, dst_lbl)
    return True

def main():
    images = sorted([p for p in RAW_IMAGES.iterdir() if p.suffix.lower() in IMAGE_EXTS])
    if not images:
        raise RuntimeError(f"No images found in {RAW_IMAGES}")

    random.Random(SEED).shuffle(images)
    n = len(images)
    n_train = int(n * 0.70)
    n_val = int(n * 0.20)

    groups = {
        "train": images[:n_train],
        "val": images[n_train:n_train + n_val],
        "test": images[n_train + n_val:],
    }

    for split in groups:
        (OUT / "images" / split).mkdir(parents=True, exist_ok=True)
        (OUT / "labels" / split).mkdir(parents=True, exist_ok=True)

    for split, items in groups.items():
        copied = sum(copy_pair(img, split) for img in items)
        print(f"{split}: {copied} pairs")

if __name__ == "__main__":
    main()
