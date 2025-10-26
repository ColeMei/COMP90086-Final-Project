## HPC quick start (what to create)

- **setup_hpc_env.sh**: Load modules, create venv, install `requirements.txt`.
- **activate_env.sh**: Activate venv and export any env vars (e.g., `PYTHONPATH`).
- **slurm_train_single.sh**: Single-job training script (SBATCH header + `python scripts/train.py --config <config>`).
- **slurm_train_array.sh** (optional): Array/batch training over multiple configs.
- **slurm_predict.sh** (optional): Inference script (SBATCH header + `python scripts/predict.py ...`).
- **submit_jobs.sh** (optional): Helper wrapper to submit one or more jobs with `sbatch`.

Minimal usage (from repo root):

```bash
# 1) Prepare env once on the cluster
bash hpc/setup_hpc_env.sh

# 2) Submit a single training job
sbatch hpc/slurm_train_single.sh configs/experiments/exp_my_run.yaml

# (Optional) Submit an array/batch
sbatch hpc/slurm_train_array.sh
```

Notes:

- Keep SBATCH headers inside the `slurm_*.sh` scripts (partition, time, gpus, mem, etc.).
- Ensure scripts/paths are referenced relative to the repo root.
