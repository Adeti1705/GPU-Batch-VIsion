# Proof-of-execution artifacts

This folder is filled by `./run.sh` on a machine with an NVIDIA GPU. Commit
everything in it after your run:

| File | What it proves |
|------|----------------|
| `gpu_info.txt` | GPU model, driver and CUDA version the code ran on |
| `run_log.txt` | Full console output of every experiment (build + 6 runs) |
| `metrics.csv` | One row per run: CPU/GPU time, speedup, throughput, verification |
| `output/` | Saved input/edge PGMs and side-by-side `*_comparison.png` files |
| `output_threshold/` | Same, but binary edge maps from the `data/sample_input` files |

Every run processes a whole batch (20-200 images) in a single execution.
