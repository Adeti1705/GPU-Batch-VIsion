// Copyright 2026. CUDA implementation of the batch image pipeline.
//
// Pipeline per image: Gaussian blur (5x5, shared-memory tiled)
//                     -> Sobel gradient magnitude (-> optional threshold).
// Images are distributed round-robin over several CUDA streams so that the
// host-to-device copy of one image overlaps with kernels/copies of others.
#include "gpu_pipeline.h"

#include <cuda_runtime.h>

#include <algorithm>
#include <string>
#include <vector>

namespace gbv {

namespace {

constexpr int kTile = 16;                          // Threads per block edge.
constexpr int kShared = kTile + 2 * kBlurRadius;   // Tile edge incl. halo.

// Blur weights live in constant memory: every thread reads the same value at
// the same time, which constant memory broadcasts in a single transaction.
__constant__ float kBlurWeights[kBlurSize * kBlurSize];

// Records the failing call and returns false from the enclosing function.
#define GBV_TRY(call)                                                  \
  do {                                                                 \
    const cudaError_t gbv_err = (call);                                \
    if (gbv_err != cudaSuccess) {                                      \
      *error = std::string(#call) + " failed: " +                      \
               cudaGetErrorString(gbv_err);                            \
      return false;                                                    \
    }                                                                  \
  } while (0)

__device__ __forceinline__ int ClampInt(int v, int lo, int hi) {
  return min(max(v, lo), hi);
}

// Reads a pixel with clamp-to-edge addressing.
__device__ __forceinline__ int PixelAt(const uint8_t* in, int x, int y,
                                       int width, int height) {
  return static_cast<int>(
      in[ClampInt(y, 0, height - 1) * width + ClampInt(x, 0, width - 1)]);
}

// 5x5 Gaussian blur. Each block cooperatively loads a (16+4)x(16+4) tile
// (with clamped borders) into shared memory, then every thread filters from
// shared memory instead of re-reading global memory 25 times.
__global__ void BlurKernel(const uint8_t* in, uint8_t* out, int width,
                           int height) {
  __shared__ uint8_t tile[kShared][kShared];
  const int x0 = blockIdx.x * kTile;
  const int y0 = blockIdx.y * kTile;
  const int tid = threadIdx.y * kTile + threadIdx.x;

  for (int i = tid; i < kShared * kShared; i += kTile * kTile) {
    const int sy = i / kShared;
    const int sx = i % kShared;
    const int gx = ClampInt(x0 + sx - kBlurRadius, 0, width - 1);
    const int gy = ClampInt(y0 + sy - kBlurRadius, 0, height - 1);
    tile[sy][sx] = in[gy * width + gx];
  }
  __syncthreads();

  const int x = x0 + threadIdx.x;
  const int y = y0 + threadIdx.y;
  if (x >= width || y >= height) return;

  float sum = 0.0f;
  for (int ky = 0; ky < kBlurSize; ++ky) {
    for (int kx = 0; kx < kBlurSize; ++kx) {
      sum += kBlurWeights[ky * kBlurSize + kx] *
             static_cast<float>(tile[threadIdx.y + ky][threadIdx.x + kx]);
    }
  }
  out[y * width + x] = static_cast<uint8_t>(sum + 0.5f);
}

// Sobel gradient magnitude with clamped borders; optional binary threshold.
__global__ void SobelKernel(const uint8_t* in, uint8_t* out, int width,
                            int height, int threshold) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= width || y >= height) return;

  const int gx = -PixelAt(in, x - 1, y - 1, width, height) +
                 PixelAt(in, x + 1, y - 1, width, height) -
                 2 * PixelAt(in, x - 1, y, width, height) +
                 2 * PixelAt(in, x + 1, y, width, height) -
                 PixelAt(in, x - 1, y + 1, width, height) +
                 PixelAt(in, x + 1, y + 1, width, height);
  const int gy = -PixelAt(in, x - 1, y - 1, width, height) -
                 2 * PixelAt(in, x, y - 1, width, height) -
                 PixelAt(in, x + 1, y - 1, width, height) +
                 PixelAt(in, x - 1, y + 1, width, height) +
                 2 * PixelAt(in, x, y + 1, width, height) +
                 PixelAt(in, x + 1, y + 1, width, height);
  const float mag = sqrtf(static_cast<float>(gx * gx + gy * gy));
  int v = static_cast<int>(fminf(mag, 255.0f));
  if (threshold > 0) v = (v >= threshold) ? 255 : 0;
  out[y * width + x] = static_cast<uint8_t>(v);
}

// Owns every CUDA resource so that early error returns never leak.
class Resources {
 public:
  struct Slot {
    cudaStream_t stream = nullptr;
    uint8_t* d_in = nullptr;
    uint8_t* d_blur = nullptr;
    uint8_t* d_out = nullptr;
  };

  Resources() = default;
  Resources(const Resources&) = delete;
  Resources& operator=(const Resources&) = delete;

  ~Resources() {
    for (Slot& s : slots) {
      if (s.d_in) cudaFree(s.d_in);
      if (s.d_blur) cudaFree(s.d_blur);
      if (s.d_out) cudaFree(s.d_out);
      if (s.stream) cudaStreamDestroy(s.stream);
    }
    if (h_in) cudaFreeHost(h_in);
    if (h_out) cudaFreeHost(h_out);
    if (start) cudaEventDestroy(start);
    if (stop) cudaEventDestroy(stop);
  }

  std::vector<Slot> slots;
  uint8_t* h_in = nullptr;   // Pinned staging buffer for all inputs.
  uint8_t* h_out = nullptr;  // Pinned staging buffer for all outputs.
  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
};

}  // namespace

bool QueryGpu(GpuInfo* info, std::string* error) {
  int count = 0;
  GBV_TRY(cudaGetDeviceCount(&count));
  if (count == 0) {
    *error = "No CUDA-capable device found.";
    return false;
  }
  cudaDeviceProp prop;
  GBV_TRY(cudaGetDeviceProperties(&prop, 0));
  info->name = prop.name;
  info->compute_major = prop.major;
  info->compute_minor = prop.minor;
  info->global_mem_bytes = prop.totalGlobalMem;
  info->multiprocessors = prop.multiProcessorCount;
  return true;
}

bool RunGpuPipeline(const std::vector<Image>& inputs,
                    const PipelineParams& params, int num_streams,
                    std::vector<Image>* outputs, GpuTimings* timings,
                    std::string* error) {
  if (inputs.empty() || num_streams < 1) {
    *error = "Need at least one image and one stream.";
    return false;
  }

  // Byte offset of each image inside the pinned staging buffers.
  std::vector<size_t> offsets(inputs.size());
  size_t total_bytes = 0;
  size_t max_bytes = 0;
  for (size_t i = 0; i < inputs.size(); ++i) {
    offsets[i] = total_bytes;
    total_bytes += inputs[i].size();
    max_bytes = std::max(max_bytes, inputs[i].size());
  }

  Resources res;
  GBV_TRY(cudaFree(0));  // Force context creation before timing starts.
  GBV_TRY(cudaMemcpyToSymbol(kBlurWeights, params.blur_kernel.data(),
                             sizeof(float) * kBlurSize * kBlurSize));

  // Pinned (page-locked) memory is required for truly asynchronous copies.
  GBV_TRY(cudaHostAlloc(reinterpret_cast<void**>(&res.h_in), total_bytes,
                        cudaHostAllocDefault));
  GBV_TRY(cudaHostAlloc(reinterpret_cast<void**>(&res.h_out), total_bytes,
                        cudaHostAllocDefault));
  for (size_t i = 0; i < inputs.size(); ++i) {
    std::copy(inputs[i].pixels.begin(), inputs[i].pixels.end(),
              res.h_in + offsets[i]);
  }

  // One stream plus its own device buffers per slot, so streams never share
  // intermediate data.
  res.slots.resize(num_streams);
  for (Resources::Slot& s : res.slots) {
    GBV_TRY(cudaStreamCreate(&s.stream));
    GBV_TRY(cudaMalloc(reinterpret_cast<void**>(&s.d_in), max_bytes));
    GBV_TRY(cudaMalloc(reinterpret_cast<void**>(&s.d_blur), max_bytes));
    GBV_TRY(cudaMalloc(reinterpret_cast<void**>(&s.d_out), max_bytes));
  }
  GBV_TRY(cudaEventCreate(&res.start));
  GBV_TRY(cudaEventCreate(&res.stop));

  // Streams are "blocking" streams, so events on the legacy default stream
  // (0) bracket the work of all of them.
  GBV_TRY(cudaEventRecord(res.start, 0));
  for (size_t i = 0; i < inputs.size(); ++i) {
    Resources::Slot& s = res.slots[i % num_streams];
    const int w = inputs[i].width;
    const int h = inputs[i].height;
    const dim3 block(kTile, kTile);
    const dim3 grid((w + kTile - 1) / kTile, (h + kTile - 1) / kTile);

    GBV_TRY(cudaMemcpyAsync(s.d_in, res.h_in + offsets[i], inputs[i].size(),
                            cudaMemcpyHostToDevice, s.stream));
    BlurKernel<<<grid, block, 0, s.stream>>>(s.d_in, s.d_blur, w, h);
    SobelKernel<<<grid, block, 0, s.stream>>>(s.d_blur, s.d_out, w, h,
                                              params.threshold);
    GBV_TRY(cudaGetLastError());
    GBV_TRY(cudaMemcpyAsync(res.h_out + offsets[i], s.d_out, inputs[i].size(),
                            cudaMemcpyDeviceToHost, s.stream));
  }
  GBV_TRY(cudaEventRecord(res.stop, 0));
  GBV_TRY(cudaEventSynchronize(res.stop));
  GBV_TRY(cudaDeviceSynchronize());

  float ms = 0.0f;
  GBV_TRY(cudaEventElapsedTime(&ms, res.start, res.stop));
  timings->total_ms = ms;

  outputs->resize(inputs.size());
  for (size_t i = 0; i < inputs.size(); ++i) {
    Image& out = (*outputs)[i];
    out.width = inputs[i].width;
    out.height = inputs[i].height;
    out.pixels.assign(res.h_out + offsets[i],
                      res.h_out + offsets[i] + inputs[i].size());
  }
  return true;
}

}  // namespace gbv
