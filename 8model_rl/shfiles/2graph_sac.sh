#!/bin/bash
#SBATCH --job-name=r2
#SBATCH --partition=gpu
#SBATCH --output=/home/rahuldixit/aksh/rl_project/8model_rl/outputs/graph_sac/logs/o2_graph_sac_%j.log
#SBATCH --error=/home/rahuldixit/aksh/rl_project/8model_rl/outputs/graph_sac/logs/e2_graph_sac_%j.log
#SBATCH --gres=shard:10
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --time=0

echo "=========================================="
echo " JOB STARTED ON: $(date)"
echo " Agent: graph_sac"
echo "=========================================="

module purge
module load anaconda3-2024.2 || module load anaconda3

eval "$(conda shell.bash hook)"
source /nfsroot/apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh 2>/dev/null || \
  source $(conda info --base)/etc/profile.d/conda.sh
conda config --set auto_activate_base false

# ─────────────────────────────────────────────
# Env: isolated per agent, reuse if exists
# ─────────────────────────────────────────────
ENV_NAME="rl_graph_sac"

if conda env list | grep -q "^${ENV_NAME} "; then
    echo "Env '${ENV_NAME}' exists. Activating..."
else
    echo "Env '${ENV_NAME}' not found. Creating..."
    conda create -n ${ENV_NAME} python=3.10 -y
fi

conda activate ${ENV_NAME}

if [[ "$CONDA_DEFAULT_ENV" != "${ENV_NAME}" ]]; then
    echo "ERROR: Failed to activate '${ENV_NAME}'"; exit 1
fi
echo "Active env: $CONDA_DEFAULT_ENV"

# ─────────────────────────────────────────────
# KEY FIX: Compute nodes have no internet.
# Only install packages if torch is NOT already
# importable (i.e. env was freshly created).
# If already installed → skip all pip installs.
# ─────────────────────────────────────────────
if python -c "import torch" 2>/dev/null; then
    echo "torch already installed — skipping pip installs."
else
    echo "torch not found — installing packages..."
    echo "NOTE: This requires internet. Run from login node if this fails."
    pip install --upgrade --no-cache-dir pip
    pip install --no-cache-dir torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu121
    pip install --no-cache-dir \
        nvidia-nvjitlink-cu12 \
        nvidia-cuda-runtime-cu12 \
        nvidia-cublas-cu12 \
        nvidia-cudnn-cu12
    pip install --no-cache-dir \
        "numpy==1.26.4" scipy scikit-learn tqdm matplotlib seaborn
fi

# ─────────────────────────────────────────────
# CUDA lib path — search both conda env AND
# ~/.local (pip sometimes installs nvidia libs there)
# ─────────────────────────────────────────────
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:$LD_LIBRARY_PATH"

for d in $(find $HOME/.local/lib -type f -name "libnvJitLink*" 2>/dev/null | xargs -I{} dirname {} | sort -u); do
    export LD_LIBRARY_PATH="${d}:$LD_LIBRARY_PATH"
    echo "libnvJitLink found at: ${d}"
done

export MPLBACKEND=Agg

# ─────────────────────────────────────────────
# GPU check
# ─────────────────────────────────────────────
nvidia-smi
python -c "
import torch
print('PyTorch :', torch.__version__)
print('CUDA    :', torch.cuda.is_available())
print('GPU     :', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')
" || { echo "torch import failed — abort."; exit 1; }

# ─────────────────────────────────────────────
# Output dirs + run
# ─────────────────────────────────────────────
mkdir -p /home/rahuldixit/aksh/rl_project/8model_rl/outputs/graph_sac/{logs,plots,results,checkpoints}

echo "=========================================="
echo " STARTING graph_sac"
echo "=========================================="

python /home/rahuldixit/aksh/rl_project/8model_rl/code/graph_sac.py

echo "=========================================="
echo " JOB FINISHED ON: $(date)"
echo "=========================================="
