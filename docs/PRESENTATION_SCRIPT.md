# Presentation script (target 7-8 minutes)

Record screen + voice (Zoom, OBS, or Loom). It must be **at least 5 minutes**
(rubric: under 5 min = 5/20 points). Upload to YouTube (unlisted is fine) or
Drive/Box with public access, and put the link in the submission.

| Time | Section | What to show and say |
|------|---------|----------------------|
| 0:00-0:45 | Goal | The problem: many small images, one run. State the pipeline: blur -> Sobel. Show the README. |
| 0:45-2:00 | Algorithm | Explain Gaussian blur and Sobel in plain words. Show `artifacts/output/image_0000_comparison.png` (left input, right edges). |
| 2:00-4:30 | Code walkthrough | Open `src/gpu_pipeline.cu`. (1) Tiled `BlurKernel`: tile + halo, `__syncthreads`. (2) Constant memory weights. (3) Pinned memory and the stream loop in `RunGpuPipeline`. (4) Why each stream has its own buffers. |
| 4:30-5:30 | CLI and repo | Show `--help`, `Makefile`, `run.sh`, the repo layout, and cpplint/Google style. |
| 5:30-7:00 | Live demo | Run `./run.sh quick` (or show the finished `run_log.txt`). Point out the device name, the 1-stream vs 4-stream timings, speedup, and `Verification ... PASS`. Open `metrics.csv`. |
| 7:00-8:00 | Challenges + next steps | Pinned memory requirement, verification tolerance, copy-bound behavior. Next steps: separable filter, Nsight Systems timeline, multi-GPU, color images. |

Tips: have the terminal font large; run the demo once beforehand so the GPU is
warm; say the numbers aloud (e.g. "4 streams were X times faster than 1").
