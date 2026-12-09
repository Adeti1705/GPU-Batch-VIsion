// Copyright 2026. Host-only stand-in for gpu_pipeline.cu, used by
// `make test_host` to exercise CLI, I/O, verification and CSV logic on
// machines without CUDA. NOT used in the real build.
#include <string>
#include <vector>

#include "cpu_reference.h"
#include "gpu_pipeline.h"

namespace gbv {

bool QueryGpu(GpuInfo* info, std::string*) {
  info->name = "HOST STUB (no GPU)";
  return true;
}

bool RunGpuPipeline(const std::vector<Image>& inputs,
                    const PipelineParams& params, int, std::vector<Image>* out,
                    GpuTimings* timings, std::string*) {
  for (const Image& img : inputs) out->push_back(RunCpuPipeline(img, params));
  timings->total_ms = 1.0f;
  return true;
}

}  // namespace gbv
