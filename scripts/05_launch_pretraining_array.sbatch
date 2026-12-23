#!/bin/bash
# ===================================================================
# ✧ SLURM Job Array for PROD Pre-training v1.0
# ✧ 1 TASK / 1 GPU / 1 EXPERIMENT
# ===================================================================

# --- ALLOCATION DIRECTIVES (ARRAY MODE: 1 JOB / 1 GPU) ---
#SBATCH --job-name=qapt_preentrainement_array # Job name
#SBATCH -A XXX                          # A100 project account (xxx@a100)
#SBATCH -C a100                         # A100 80GB constraint (partition gpu_p5)
#SBATCH --qos=qos_gpu_a100-t3           # A100 QoS (max 20h)
#SBATCH --time=20:00:00                 # Max time (A100 slower than H100: max of t3)
#SBATCH --hint=nomultithread

# --- LOG MANAGEMENT (ARRAY MODE) ---
# %A = Job ID (ex: 305813), %a = Task ID (ex: 0, 1, 2...)
# Ensure the logs/slurm/ folder exists
# mkdir -p logs/slurm
#SBATCH --output=logs/slurm/%x-%A_%a.out
#SBATCH --error=logs/slurm/%x-%A_%a.err

# --- ARRAY PARAMETERS (1 GPU per task) ---
#SBATCH --nodes=1
#SBATCH --ntasks=1                      # 1 single main process
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1                    # 1 single GPU
#SBATCH --cpus-per-task=8               # CPU per GPU ratio on A100 nodes (64 cores / 8 GPUs)

# --- EXPERIMENT GRID DEFINITION ---
# (Based on config.yml: 1 model * 8 schemes = 8 jobs)
# We run max 24 concurrent jobs (JZ courtesy limit)
#SBATCH --array=0-19%20

set -x -e

# src/config/core.py derives the data/cache roots from $WORK and $SCRATCH:
# refuse to run if the submitting shell did not export them.
: "${WORK:?WORK must be exported before sbatch}"
: "${SCRATCH:?SCRATCH must be exported before sbatch}"

# ========= ✧ EXPERIMENT GRID DEFINITION ✧ =========
# (Must match config.yml)
MODELS=(
   "camembert-base"
   "Dr-BERT/DrBERT-7GB"
)

# Schemes with 'enabled: true' in config.yml
QUANT_SCHEMES=(
    "FP32_Baseline"
    "LSQ_E8W8A8"
    "LSQ_E4W4A4"
    "LSQ_E6W2A6"
    "LSQ_E2W2A2"
    "BitNet_E6W1.58A6"
    "LSQ_E4W2A4"  # last, so that the indices of the other schemes of a model do not move
)

# --- Build combinations ---
COMBOS=()
for model in "${MODELS[@]}"; do
    for quant in "${QUANT_SCHEMES[@]}"; do
        # Format: "model_id|quant_name"
        COMBOS+=("$model|$quant")
    done
done
TOTAL=${#COMBOS[@]}
echo "TOTAL COMBINATIONS: $TOTAL"

# --- Handle array (logic from tuto_jeanzay_1 example) ---
if (( SLURM_ARRAY_TASK_ID >= TOTAL )); then
    echo "Index ${SLURM_ARRAY_TASK_ID} >= TOTAL ${TOTAL} → nothing to do."
    exit 0
fi

IFS='|' read -r MODEL_ID QUANT_NAME <<< "${COMBOS[$SLURM_ARRAY_TASK_ID]}"

echo "======================================================"
echo "✧ Launching Task ${SLURM_ARRAY_TASK_ID}/${TOTAL}"
echo "✧ Model        : ${MODEL_ID}"
echo "✧ Quant.       : ${QUANT_NAME}"
echo "======================================================"
# ============================================================


# --- ENVIRONMENT MANAGEMENT (Identical to 05_...) ---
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

# --- ✧ SINGLE TASK LAUNCH ✧ ---
# Export variables that the Python script will read
export MODEL_ID="$MODEL_ID"
export QUANT_NAME="$QUANT_NAME"

echo "🚀 Launching orchestrator in SINGLE TASK mode..."
srun python -m src.orchestrators.run_pretraining_array

echo "✅ Task ${SLURM_ARRAY_TASK_ID} (${MODEL_ID} / ${QUANT_NAME}) completed."