#!/bin/bash
# ===================================================================
# SLURM Job for PROD Tokenization v1.0
# ===================================================================

# --- OFFICIAL ALLOCATION DIRECTIVES
#SBATCH --job-name=qapt_pretokenization
#SBATCH -A XXX                          # A100 project account (xxx@a100)
#SBATCH -C a100                         # A100 80GB constraint (partition gpu_p5)
#SBATCH --qos=qos_gpu_a100-t3           # A100 QoS (max 20h); dev slots are kept for others
#SBATCH --gres=gpu:1                    # Request 1 GPU (which unlocks access to the node)
#SBATCH --ntasks=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8               # CPUs of 1 A100 GPU (64 cores / 8 GPUs); CPU-only work
#SBATCH --time=20:00:00                 # full NACHOS: ~7 h estimated, one process gets 76% of the corpus
#SBATCH --hint=nomultithread

# --- LOG MANAGEMENT ---
#SBATCH --output=logs/slurm/%x-%j.out    # Log files renamed for clarity
#SBATCH --error=logs/slurm/%x-%j.err     # Job name (%x) and ID (%j) will be used

set -x -e
: "${WORK:?WORK must be exported before sbatch}"
: "${SCRATCH:?SCRATCH must be exported before sbatch}"

export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1

echo "Compute nodes allocated. Aligning base modules..."
# Load the module system inside the job: a job submitted from a non-login shell
# (e.g. ssh "cmd") does not inherit the `module` function. Do it before the venv
# (/etc/profile may reset PATH); `|| true` because profile scripts may return non-zero.
{ set +x; } 2>/dev/null; source /etc/profile >/dev/null 2>&1 || true; set -x
: "${WORK:?WORK emptied by /etc/profile}"
: "${SCRATCH:?SCRATCH emptied by /etc/profile}"
module purge
module load arch/a100

# Run the code of the tree we submitted from (frozen campaign worktree or clone)
cd "$SLURM_SUBMIT_DIR"

# Python environment: venv on SCRATCH, installed by `poetry sync --no-root` from poetry.lock
# (provenance in cache/venvs/qapt.provenance.txt). Not on WORK (inode quota) nor $HOME (3 GiB).
source "${SCRATCH}/prod/Quantization-Aware-Pre-Training/cache/venvs/qapt/bin/activate"
# Library caches (Hugging Face, torch, matplotlib...) on SCRATCH, never in $HOME
export XDG_CACHE_HOME="${SCRATCH}/prod/Quantization-Aware-Pre-Training/cache"

echo "✅ Environment ready: $(command -v python)"
echo "🚀 Launching pre-tokenization orchestrator..."

srun python -m src.orchestrators.run_pretokenization

echo "✅ Pre-tokenization pipeline completed."