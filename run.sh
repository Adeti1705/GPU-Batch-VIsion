#!/usr/bin/env bash
# Builds the project, runs several experiments and stores proof-of-execution
# artifacts (log, CSV metrics, GPU info, sample images) in ./artifacts.
#   ./run.sh            full run (default)
#   ./run.sh quick      small run, useful for a first test
set -euo pipefail
cd "$(dirname "$0")"

MODE="${1:-full}"
if [[ "$MODE" == "quick" ]]; then
  N=20; W=256; H=256
else
  N=200; W=512; H=512
fi

mkdir -p artifacts
LOG=artifacts/run_log.txt
: > "$LOG"
rm -f artifacts/metrics.csv

{
  echo "Run started: $(date -u +"%Y-%m-%dT%H:%M:%SZ")"
  echo "--- nvidia-smi ---"
  nvidia-smi 2>&1 || echo "nvidia-smi not available"
  echo "--- nvcc ---"
  nvcc --version 2>&1 || echo "nvcc not found"
} | tee artifacts/gpu_info.txt "$LOG" > /dev/null

make build 2>&1 | tee -a "$LOG"

run() {
  echo | tee -a "$LOG"
  echo ">>> bin/gpu_batch_vision $*" | tee -a "$LOG"
  ./bin/gpu_batch_vision "$@" 2>&1 | tee -a "$LOG"
}

# 1. Baseline: one stream, so copies and kernels never overlap.
run --num_images "$N" --width "$W" --height "$H" --streams 1 --save_count 0
# 2. Overlapping copies/kernels with 2, 4 and 8 streams.
run --num_images "$N" --width "$W" --height "$H" --streams 2 --save_count 0
run --num_images "$N" --width "$W" --height "$H" --streams 4 --save_count 0
run --num_images "$N" --width "$W" --height "$H" --streams 8 --save_count 0
# 3. Saved sample images (gradient magnitude) from the 4-stream configuration.
run --num_images "$N" --width "$W" --height "$H" --streams 4 --save_count 6 \
    --output_dir artifacts/output
# 4. Binary edge map with threshold, on the sample PGM files in data/.
run --input_dir data/sample_input --streams 4 --threshold 90 --save_count 4 \
    --output_dir artifacts/output_threshold

python3 scripts/pgm_to_png.py artifacts/output | tee -a "$LOG"
python3 scripts/pgm_to_png.py artifacts/output_threshold | tee -a "$LOG"

echo | tee -a "$LOG"
echo "Done. Proof-of-execution files are in ./artifacts" | tee -a "$LOG"
