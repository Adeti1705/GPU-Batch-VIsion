# Project description: GPU Batch Vision

> Paste this text into the "short text description" field of the submission.

## Purpose

Many real-world image workloads (security cameras, medical slides, satellite
tiles) are not one huge image but thousands of small ones. This project
builds a CUDA pipeline that processes **a whole batch of images in a single
execution**: Gaussian blur followed by Sobel edge detection. The goal was to go
beyond one-kernel-per-image "hello world" code and study how **streams,
pinned memory and shared memory** change throughput on a batch workload.

## Algorithms and kernels

1. **BlurKernel** (5x5 Gaussian). Each 16x16 block loads a 20x20 tile
   (tile + 2-pixel halo, clamped at borders) into shared memory, then every
   thread filters from shared memory. Weights sit in constant memory so all
   threads in a warp read the same address (broadcast).
2. **SobelKernel**. Computes horizontal and vertical gradients on the blurred
   image, takes the magnitude, saturates to 255 and optionally thresholds to a
   binary edge map.
3. **Stream scheduling.** Images are assigned round-robin to S streams. Each
   stream owns private device buffers and executes
   `H2D copy -> blur -> Sobel -> D2H copy` asynchronously, so the copy of
   image k+1 overlaps with the kernels of image k. Host buffers are pinned
   (`cudaHostAlloc`), which `cudaMemcpyAsync` requires for real overlap.
4. **CPU reference** (`cpu_reference.cc`) runs the same algorithm
   sequentially and is used to verify every pixel of every image.

## Inputs, outputs and evidence

* Input: synthetic 8-bit images (gradient + random shapes + Gaussian noise,
  seeded for reproducibility) or any binary PGM files via `--input_dir`.
* Output: edge-map PGM/PNG images, `metrics.csv`, `run_log.txt` and
  `gpu_info.txt`, all committed in `artifacts/`.
* Each main run processes 200 images of 512x512 (52.4 megapixels) in one
  execution on an NVIDIA L4; a further run processes 8 PGM files from
  `data/sample_input`.

## Results

NVIDIA L4, 200 images of 512x512, single-thread CPU baseline. GPU time
includes copies and kernels (not CUDA context creation).

| Streams | CPU ms | GPU ms | Speedup | Images/s |
|---------|--------|--------|---------|----------|
| 1 | 1558.7 | 12.92 | 120.6x | 15,478 |
| 2 | 1562.4 | 7.65 | 204.2x | 26,143 |
| 4 | 1560.4 | 5.46 | 286.0x | 36,658 |
| 8 | 1561.7 | 5.24 | 298.3x | 38,199 |

Going from 1 to 2 streams cut GPU time by about 41% and 2 to 4 by about 29%,
but 4 to 8 gained only about 4%. Once copies and kernels overlap well, the
transfers (and the GPU's copy engines) likely become the limit, so extra
streams add little. I did not profile this, so it is a hypothesis; Nsight
Systems would confirm it. The speedup is against a single CPU thread, so a
multithreaded CPU would narrow the gap.

## Challenges and lessons learned

* **Async copies silently serialize with pageable memory.** Switching staging
  buffers to pinned memory is what makes stream overlap possible.
* **Streams must not share scratch buffers.** Each stream has its own input,
  intermediate and output buffers; sharing them would create data races.
* **Timing a multi-stream pipeline.** Events recorded on the default stream
  bracket the work of all (blocking) streams, so `total_ms` includes copies and
  kernels, which is the honest number for an end-to-end pipeline.
* **GPU and CPU do not match bit for bit.** Verification therefore accepts
  differences of 1 grey level and allows 0.01% of pixels to differ more.
* **Halo handling in shared memory.** Loading the border cells with clamped
  coordinates in a strided loop was the trickiest part of the tiled blur.
* **Small images are transfer-bound.** The kernels are cheap, so end-to-end
  speedup depends heavily on copy/compute overlap.
* **Verification mismatch.** In my L4 runs the GPU and CPU differed by up to 3
  grey levels, with 330 of 52.4 million pixels off by more than 1. My
  explanation is fused multiply-add rounding in the blur, amplified by the
  Sobel step; the results are still visually identical and the check passes
  with a 0.01% tolerance. To confirm the cause, rebuild with `-fmad=false`
  and see whether the difference disappears.

## Next steps

Separable blur (two 1D passes), NPP or cuDNN comparison, color images,
`cudaGraph` capture of the per-image pipeline, multi-GPU batch splitting, and
profiling the timeline with Nsight Systems (`nsys profile ./bin/gpu_batch_vision`).
