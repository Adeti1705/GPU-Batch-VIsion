// Copyright 2026. Sequential CPU reference used to verify the GPU output.
#ifndef GPU_BATCH_VISION_SRC_CPU_REFERENCE_H_
#define GPU_BATCH_VISION_SRC_CPU_REFERENCE_H_

#include "image.h"
#include "pipeline_params.h"

namespace gbv {

// Gaussian blur -> Sobel gradient magnitude (-> optional threshold).
Image RunCpuPipeline(const Image& input, const PipelineParams& params);

}  // namespace gbv

#endif  // GPU_BATCH_VISION_SRC_CPU_REFERENCE_H_
