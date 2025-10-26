#!/usr/bin/env python3
"""
Simple ensembling utility: average or median across multiple prediction CSVs.

Usage:
    python scripts/ensemble.py \
        --inputs results/experiments/expA/preds.csv results/experiments/expB/preds.csv \
        --id-col id --pred-col prediction \
        --method mean \
        --output results/experiments/ensemble/ensemble_mean.csv

CSV format expected:
    id,prediction
    train_dish_0001,123.4
    ...
"""

from pathlib import Path
import argparse
import pandas as pd


def load_csv(path: Path, id_col: str, pred_col: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    if id_col not in df.columns or pred_col not in df.columns:
        raise ValueError(f"Missing required columns in {path}: {id_col}, {pred_col}")
    return df[[id_col, pred_col]].rename(columns={pred_col: path.stem})


def ensemble(inputs, id_col: str, pred_col: str, method: str) -> pd.DataFrame:
    base = None
    frames = []
    for p in inputs:
        df = load_csv(Path(p), id_col, pred_col)
        frames.append(df.set_index(id_col))
    stacked = pd.concat(frames, axis=1, join='inner')
    if method == 'mean':
        agg = stacked.mean(axis=1)
    elif method == 'median':
        agg = stacked.median(axis=1)
    else:
        raise ValueError("method must be 'mean' or 'median'")
    out = agg.reset_index()
    out.columns = [id_col, 'prediction']
    return out


def main():
    parser = argparse.ArgumentParser(description='Ensemble multiple prediction CSVs')
    parser.add_argument('--inputs', nargs='+', required=True, help='List of input CSV files')
    parser.add_argument('--id-col', type=str, default='id', help='ID column name')
    parser.add_argument('--pred-col', type=str, default='prediction', help='Prediction column name')
    parser.add_argument('--method', type=str, default='mean', choices=['mean', 'median'], help='Aggregation method')
    parser.add_argument('--output', type=str, required=True, help='Output CSV path')
    args = parser.parse_args()

    out_dir = Path(args.output).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    df = ensemble(args.inputs, args.id_col, args.pred_col, args.method)
    df.to_csv(args.output, index=False)
    print(f"✓ Saved ensemble to {args.output} ({len(df)} rows)")


if __name__ == '__main__':
    main()


