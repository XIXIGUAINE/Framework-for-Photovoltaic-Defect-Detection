from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "datasets/solar_crack"
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def check_split(split: str):
    image_dir = DATASET / "images" / split
    label_dir = DATASET / "labels" / split

    images = [p for p in image_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS]
    missing_labels = []
    invalid_lines = []
    class_counts = Counter()
    box_count = 0

    for img in images:
        label = label_dir / f"{img.stem}.txt"
        if not label.exists():
            missing_labels.append(img.name)
            continue

        for line_no, raw in enumerate(label.read_text(encoding="utf-8").splitlines(), start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) != 5:
                invalid_lines.append((label.name, line_no, "field_count", line))
                continue
            try:
                cls = int(parts[0])
                x, y, w, h = map(float, parts[1:])
            except ValueError:
                invalid_lines.append((label.name, line_no, "not_numeric", line))
                continue

            if cls < 0 or not all(0.0 <= v <= 1.0 for v in (x, y, w, h)) or w <= 0 or h <= 0:
                invalid_lines.append((label.name, line_no, "out_of_range", line))
                continue

            class_counts[cls] += 1
            box_count += 1

    print(f"\n[{split}] images={len(images)}, boxes={box_count}, classes={dict(class_counts)}")
    print(f"Missing labels: {len(missing_labels)}")
    for name in missing_labels[:10]:
        print("  ", name)

    print(f"Invalid label lines: {len(invalid_lines)}")
    for item in invalid_lines[:10]:
        print("  ", item)

    return not missing_labels and not invalid_lines and len(images) > 0

def main():
    statuses = [check_split(s) for s in ("train", "val", "test")]
    if all(statuses):
        print("\nDataset check passed.")
    else:
        print("\nDataset check found issues, or one/more splits are empty.")
        print("The test split may be left empty if you do not plan to use it.")

if __name__ == "__main__":
    main()
