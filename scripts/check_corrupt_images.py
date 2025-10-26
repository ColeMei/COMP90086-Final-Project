#!/usr/bin/env python3
"""
Quick dataset integrity checker for original layout.

Scans data/{split}/color and data/{split}/depth_raw for missing/corrupt files.

Usage:
    python scripts/check_corrupt_images.py --split train
    python scripts/check_corrupt_images.py --split test
"""

from pathlib import Path
import argparse
from PIL import Image


def validate_image(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return True
    except Exception:
        return False


def scan_split(root: Path, split: str):
    rgb_dir = root / split / 'color'
    depth_dir = root / split / 'depth_raw'
    missing = 0
    corrupt = 0
    total = 0

    for dish_dir in sorted([d for d in rgb_dir.iterdir() if d.is_dir()]):
        total += 1
        rgb = dish_dir / 'rgb.png'
        depth = depth_dir / dish_dir.name / 'depth_raw.png'
        if not rgb.exists() or not depth.exists():
            missing += 1
            print(f"Missing: {dish_dir.name}")
            continue
        if not validate_image(rgb) or not validate_image(depth):
            corrupt += 1
            print(f"Corrupt: {dish_dir.name}")

    print(f"\nChecked {split}: total={total}, missing={missing}, corrupt={corrupt}")


def main():
    parser = argparse.ArgumentParser(description='Check original dataset images for corruption/missing files')
    parser.add_argument('--root', type=str, default='data', help='Dataset root directory')
    parser.add_argument('--split', type=str, default='train', choices=['train', 'test'], help='Dataset split')
    args = parser.parse_args()

    scan_split(Path(args.root), args.split)


if __name__ == '__main__':
    main()


