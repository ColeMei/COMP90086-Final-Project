"""
Unified preprocessing script (hybrid-only).

Usage:
    python scripts/preprocess.py --method hybrid --split train --save-masks
    python scripts/preprocess.py --method hybrid --split test --save-masks
    python scripts/preprocess.py --method hybrid --split all --save-masks
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

import argparse
from pathlib import Path
from preprocessing.hybrid import preprocess_hybrid
import cv2
import numpy as np
from tqdm import tqdm


def main():
    parser = argparse.ArgumentParser(description='Preprocess dataset')
    parser.add_argument(
        '--method',
        type=str,
        default='hybrid',
        choices=['hybrid'],
        help='Preprocessing method (hybrid only)'
    )
    parser.add_argument(
        '--split',
        type=str,
        default='all',
        choices=['train', 'test', 'all'],
        help='Dataset split to process'
    )
    # legacy args removed in hybrid-only mode
    parser.add_argument(
        '--save-masks',
        action='store_true',
        help='Save binary masks'
    )
    
    args = parser.parse_args()
    
    # Determine splits to process
    splits = ['train', 'test'] if args.split == 'all' else [args.split]
    
    # Process each split
    for split in splits:
        if args.method == 'hybrid':
            print(f"\n{'='*60}")
            print(f"Processing {split} split with hybrid (OD + SLIC) preprocessing")
            print(f"{'='*60}\n")
            preprocess_hybrid(split, save_masks=args.save_masks)


if __name__ == '__main__':
    main()
