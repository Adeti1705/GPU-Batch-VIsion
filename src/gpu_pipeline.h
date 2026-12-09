// Copyright 2026. CUDA implementation of the batch image pipeline.
#ifndef GPU_BATCH_VISION_SRC_GPU_PIPELINE_H_
#define GPU_BATCH_VISION_SRC_GPU_PIPELINE_H_

#include <string>
#include <vector>

#include "image.h"
#include "pipeline_params.h"

namespace gbv {

struct GpuInfo {
  std::string name;
  int compute_major = 0;
  int compute_minor = 0;
  size_t global_mem_bytes = 0;
  int multiprocessors = 0;
};

struct GpuTimings {
  float total_ms = 0.0f;  // H2D copies + kernels + D2H copies, all streams.
};

// Returns false (and fills `error`) if no usable CUDA device exists.
bool QueryGpu(GpuInfo* info, std::string* error);

// Processes every image on the GPU using `num_streams` CUDA streams, so
// transfers of one image overlap with kernels of another.
// Returns false (and fills `error`) on failure.
bool RunGpuPipeline(const std::vector<Image>& inputs,
                    const PipelineParams& params, int num_streams,
                    std::vector<Image>* outputs, GpuTimings* timings,
                    std::string* error);

}  // namespace gbv

#endif  // GPU_BATCH_VISION_SRC_GPU_PIPELINE_H_
