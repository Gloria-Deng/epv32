#!/usr/bin/env bash
set -euo pipefail

cd "$SLURM_SUBMIT_DIR"
mkdir -p outputs data/train data/test
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export PYTHONUNBUFFERED=1
python_bin="${EPV_PYTHON:-$HOME/miniconda3/bin/python}"
if [[ ! -x "$python_bin" ]]; then
    python_bin="$(command -v python3)"
fi
export PYTHONPATH="$PWD/deps${PYTHONPATH:+:$PYTHONPATH}"
printf 'HPC_CLUSTER_START job=%s cores=%s\n' "$SLURM_JOB_ID" "$SLURM_CPUS_PER_TASK"
"$python_bin" -c 'import sys; print("HPC_PYTHON", sys.version.split()[0]); assert sys.version_info >= (3, 8)'
if ! "$python_bin" -c 'import torch, numpy; print("HPC_RUNTIME", torch.__version__, numpy.__version__)'; then
    "$python_bin" -m pip install --no-input --disable-pip-version-check --target "$PWD/deps" \
        --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple 'torch==2.4.1+cpu' 'numpy==1.26.4'
    "$python_bin" -c 'import torch, numpy; print("HPC_RUNTIME", torch.__version__, numpy.__version__)'
fi

download() {
    local archive="$1"
    local bytes="$2"
    if [[ -f "04_数据与参考/data/$archive" ]] && [[ "$(wc -c < "04_数据与参考/data/$archive")" == "$bytes" ]]; then
        return
    fi
    printf 'DATA_DOWNLOAD_START %s\n' "$archive"
    curl --fail --location --retry 3 --connect-timeout 15 --max-time 1200 \
        --silent --show-error -o "04_数据与参考/data/$archive.partial" \
        "https://storage.googleapis.com/download.tensorflow.org/data/$archive"
    [[ "$(wc -c < "04_数据与参考/data/$archive.partial")" == "$bytes" ]]
    mv "04_数据与参考/data/$archive.partial" "04_数据与参考/data/$archive"
}
download speech_commands_v0.02.tar.gz 2428923189
download speech_commands_test_set_v0.02.tar.gz 112563277
tar -xzf data/speech_commands_v0.02.tar.gz -C data/train
tar -xzf data/speech_commands_test_set_v0.02.tar.gz -C data/test
test_count="$(find data/test -name '*.wav' -type f | wc -l)"
printf 'HPC_DATA_READY test_wav=%s\n' "$test_count"
[[ "$test_count" == 4890 ]]
export EPV_HPC_WORKERS="$((SLURM_CPUS_PER_TASK > 28 ? 24 : SLURM_CPUS_PER_TASK - 4))"
if [[ "$EPV_HPC_WORKERS" -lt 1 ]]; then EPV_HPC_WORKERS=1; fi
"$python_bin" tools/train_kws.py train --data-root data/train --state-out outputs/model.pt \
    --metrics-out outputs/train.json --epochs 30 --batch-size 128 --workers "$EPV_HPC_WORKERS" \
    --cache-features --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
"$python_bin" tools/train_kws.py quantize --state outputs/model.pt --data-root data/train \
    --full-calibration --out outputs --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
"$python_bin" tools/train_kws.py eval --state outputs/model.pt --data-root data/train \
    --test-root data/test --bundle outputs --out outputs/eval.json --remote-hpc --hpc-job-id "$SLURM_JOB_ID"
printf 'HPC_KWS_RESULTS_READY job=%s\n' "$SLURM_JOB_ID"
