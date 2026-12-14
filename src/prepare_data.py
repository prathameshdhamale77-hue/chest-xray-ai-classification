import argparse
import random
import shutil
from pathlib import Path
from sklearn.model_selection import train_test_split
from src.config import CLASS_NAMES, SEED

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

def collect_images(source: Path):
    records = []
    for label in CLASS_NAMES:
        class_dir = source / label
        if not class_dir.exists():
            # Support the usual Kaggle train/val/test nested layout.
            candidates = []
            for split in ("train", "val", "test"):
                candidates.extend((source / split / label).glob("*"))
        else:
            candidates = list(class_dir.glob("*"))
        for path in candidates:
            if path.is_file() and path.suffix.lower() in EXTENSIONS:
                records.append((path, label))
    return records

def main():
    parser = argparse.ArgumentParser(description="Create stratified train/val/test image folders.")
    parser.add_argument("--source", type=Path, default=Path("data/raw/chest_xray"))
    parser.add_argument("--output", type=Path, default=Path("data/processed"))
    parser.add_argument("--train", type=float, default=0.70)
    parser.add_argument("--val", type=float, default=0.15)
    args = parser.parse_args()

    if not (0 < args.train < 1 and 0 < args.val < 1 and args.train + args.val < 1):
        raise ValueError("train and val fractions must be positive and sum to less than 1.")

    records = collect_images(args.source)
    if not records:
        raise FileNotFoundError(
            f"No images found. Expected NORMAL/ and PNEUMONIA/ folders under {args.source} "
            "or under train/val/test."
        )

    paths = [str(p) for p, _ in records]
    labels = [label for _, label in records]
    train_paths, remaining_paths, train_labels, remaining_labels = train_test_split(
        paths, labels, train_size=args.train, random_state=SEED, stratify=labels
    )
    val_fraction_of_remaining = args.val / (1 - args.train)
    val_paths, test_paths, val_labels, test_labels = train_test_split(
        remaining_paths, remaining_labels, train_size=val_fraction_of_remaining,
        random_state=SEED, stratify=remaining_labels
    )

    if args.output.exists():
        shutil.rmtree(args.output)
    for split, split_paths, split_labels in [
        ("train", train_paths, train_labels),
        ("val", val_paths, val_labels),
        ("test", test_paths, test_labels),
    ]:
        for path_str, label in zip(split_paths, split_labels):
            src = Path(path_str)
            dest_dir = args.output / split / label
            dest_dir.mkdir(parents=True, exist_ok=True)
            # Unique filename prevents collisions across original split folders.
            dest = dest_dir / f"{src.parent.parent.name}_{src.name}"
            shutil.copy2(src, dest)

    print(f"Prepared {len(records)} images in {args.output}")
    for split in ("train", "val", "test"):
        counts = {c: len(list((args.output / split / c).glob("*"))) for c in CLASS_NAMES}
        print(f"{split}: {counts}")

if __name__ == "__main__":
    main()
