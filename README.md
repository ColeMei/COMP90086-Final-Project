# Calorie Estimation from RGB-D Images

Multi-modal calorie estimation from overhead RGB + depth food images using deep learning.

**Key Constraint**: All networks trained from scratch (no pre-trained models allowed).

## Dataset

- **Train**: 3,300 dishes | **Test**: 189 dishes
- **Resolution**: 640×480 (RGB + 16-bit depth)
- **Target**: Calorie value (0-3943 kcal)

## Project Structure

```
├── configs/                   # Experiment configurations (YAML)
│   └── experiments/           # Use experiment_template.yaml as a starting point
├── data/                      # Raw dataset (original layout)
│   ├── train/color/<dish_id>/rgb.png
│   ├── train/depth_raw/<dish_id>/depth_raw.png
│   ├── test/color/<dish_id>/rgb.png
│   ├── test/depth_raw/<dish_id>/depth_raw.png
│   └── nutrition5k_train.csv
├── src/                       # Source code
│   ├── preprocessing/         # Hybrid preprocessing (object detection + SLIC)
│   ├── data/                  # Dataset and loaders
│   ├── models/                # Early/late fusion CNNs
│   ├── training/              # Config, trainer
│   └── utils/                 # Metrics, visualization
├── scripts/                   # Executable scripts
│   ├── preprocess.py          # Apply preprocessing
│   └── train.py               # Train models
├── results/                   # Outputs
    ├── preprocessing/         # Segmented images
    └── experiments/           # Trained models, logs
```

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Quick Start

### Local Development

```bash
# Preprocess data with hybrid method (recommended)
python scripts/preprocess.py --method hybrid --split all --save-masks

# Train a single experiment (copy and edit the template as needed)
python scripts/train.py --config configs/experiments/experiment_template.yaml

# Generate predictions
python scripts/predict.py --experiment exp001_baseline_early
```

### GPU Cluster (Optional)

For faster training with GPU acceleration, see the minimal SLURM guide:

```bash
# See hpc/README.md for minimal scripts to create and sbatch usage
```

Note: Training is GPU-intensive. We trained on NVIDIA A100 GPUs on HPC.

## Architectures

- **Early Fusion**: RGB+depth → 4-channel CNN → calorie
- **Late Fusion**: Separate RGB/depth CNNs → fuse features → calorie
- **Multi-Scale Fusion**: Feature fusion at multiple resolutions
- **Volume-Based**: Physics-informed two-stage estimation
