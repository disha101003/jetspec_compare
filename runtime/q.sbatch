#!/bin/bash
#SBATCH --account=ece
#SBATCH --qos=coe-ice
#SBATCH --partition=coe-gpu
#SBATCH --gres=gpu:h100:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=100G
#SBATCH --time=00:45:00
#SBATCH --job-name=JetSpec
#SBATCH --output=data/results/logs/%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?submit from the repository root}"
root=$PWD
cd "$root/engine"
if [[ ${1:-compare} == pair ]]; then
    [[ ${CUDA_VISIBLE_DEVICES:-} == *,* ]]
else
    [[ -n ${CUDA_VISIBLE_DEVICES:-} && $CUDA_VISIBLE_DEVICES != *,* ]]
fi
if ! command -v nvcc >/dev/null || [[ -n ${ICE_CUDA_MODULE:-} ]]; then
    module load "${ICE_CUDA_MODULE:-cuda/12.9.1}"
fi
command -v nvcc
command -v g++
export CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
export CC=$(command -v gcc) CXX=$(command -v g++)
unset PYTHONPATH PYTHONHOME VIRTUAL_ENV CONDA_PREFIX LD_PRELOAD
work=$(mktemp -d "${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/jetspec-${SLURM_JOB_ID}-XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
export TMPDIR="$work" XDG_CACHE_HOME="$work/cache" HF_HOME="$work/hf"
export TRITON_CACHE_DIR="$work/triton" TORCH_EXTENSIONS_DIR="$work/extensions"
export HF_HUB_CACHE="$root/checkpoints/jet" SSD_HF_CACHE="$root/checkpoints/jet" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
runtime=$root/runtime
if [[ ! -x "$runtime/bin/python" ]]; then
    runtime=$root/.venv
fi
export PATH="$runtime/bin:$PATH"
export LD_LIBRARY_PATH="$runtime/lib:${LD_LIBRARY_PATH:-}"
nvidia-smi -L
git rev-parse HEAD
"$runtime/bin/python" - "$root/data/configs/attention-qualification.json" <<'PY'
import json,sys,torch,flashinfer
g=json.load(open(sys.argv[1]))
if (g['status'],g['gpu'],g['torch'],g['flashinfer'],g['shape']) != ('passed',torch.cuda.get_device_name(),torch.__version__,flashinfer.__version__,[32,8,128]):
    raise RuntimeError('No matching H100 qualification')
PY
export LOCAL_H100_FLASHINFER_GATE=passed

if [[ ${1:-compare} == pair ]]; then
    python -u -m bench.h100.compare_pair "${2:-gsm8k}" "${3:-0}"
    exit
fi
if [[ ${1:-compare} == jetspec ]]; then
    python -u -m bench.h100.compare_pair "${2:?dataset required}" 0 "${3:?proposal cap required}"
    exit
fi
if [[ ${1:-compare} == single ]]; then
    python -u -m bench.h100.compare_plain "${2:?dataset required}" 0 "${3:?method required}"
    exit
fi
if [[ ${1:-compare} != compare ]]; then
    echo "Usage: sbatch runtime/q.sbatch [compare [dataset [count]] | single dataset method | jetspec dataset cap | pair dataset [count]]" >&2
    exit 2
fi
python -u -m bench.h100.compare_plain "${2:-gsm8k}" "${3:-64}"
