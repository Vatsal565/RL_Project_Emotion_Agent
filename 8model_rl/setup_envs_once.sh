#!/bin/bash
# =============================================================================
# ONE-TIME SETUP SCRIPT — Run this ONCE on HPC login node (NOT via sbatch)
# Usage: bash setup_envs_once.sh
#
# Creates 8 isolated conda environments, one per RL agent.
# After this succeeds, submit your sbatch jobs.
# =============================================================================

module purge
module load anaconda3-2024.2 || module load anaconda3

eval "$(conda shell.bash hook)"
source /nfsroot/apps/compilers/anaconda3-24.2/etc/profile.d/conda.sh 2>/dev/null || \
  source $(conda info --base)/etc/profile.d/conda.sh

# Step 1: Clean corrupted cache first
echo "============================================"
echo " CLEANING CORRUPTED CONDA CACHE"
echo "============================================"
conda clean --all -y
rm -rf ~/.conda/pkgs/*
echo "Cache cleaned."

# Step 2: Create and install into each env
AGENTS=(dapo graph_sac marl_hrl mega pli_dapo plv_ppo ppo_paper sac)

for AGENT in "${AGENTS[@]}"; do
    ENV_NAME="rl_${AGENT}"
    echo ""
    echo "============================================"
    echo " Setting up: ${ENV_NAME}"
    echo "============================================"

    # Remove broken env if exists
    if conda env list | grep -q "^${ENV_NAME} "; then
        echo "Removing old env '${ENV_NAME}'..."
        conda env remove -n ${ENV_NAME} -y
    fi

    # Create fresh
    conda create -n ${ENV_NAME} python=3.10 -y
    conda activate ${ENV_NAME}

    # Install PyTorch for CUDA 12.1 (H100)
    pip install --upgrade pip
    pip install torch torchvision torchaudio \
        --index-url https://download.pytorch.org/whl/cu121

    # Install NVIDIA CUDA shared libraries (provides libnvJitLink.so.12 etc.)
    pip install nvidia-nvjitlink-cu12 \
                nvidia-cuda-runtime-cu12 \
                nvidia-cublas-cu12 \
                nvidia-cudnn-cu12

    # Scientific stack — pin numpy to avoid 2.x issues
    pip install "numpy==1.26.4" scipy scikit-learn \
                tqdm matplotlib seaborn

    # Verify
    echo "--- Verifying ${ENV_NAME} ---"
    python -c "
import torch
print('PyTorch   :', torch.__version__)
print('CUDA avail:', torch.cuda.is_available())
if torch.cuda.is_available():
    print('GPU       :', torch.cuda.get_device_name(0))
else:
    print('WARNING: CUDA not available on login node (OK if no GPU here)')
import numpy as np
print('NumPy     :', np.__version__)
print('PASS')
" && echo "✅ ${ENV_NAME} OK" || echo "❌ ${ENV_NAME} FAILED"

    conda deactivate
done

echo ""
echo "============================================"
echo " ALL ENVS SETUP COMPLETE"
echo " Now submit your sbatch jobs:"
echo "   sbatch 1dapo.sh"
echo "   sbatch 2graph_sac.sh"
echo "   ... etc"
echo "============================================"
