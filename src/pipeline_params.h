// Copyright 2026. Parameters and shared helpers for the image pipeline.
#ifndef GPU_BATCH_VISION_SRC_PIPELINE_PARAMS_H_
#define GPU_BATCH_VISION_SRC_PIPELINE_PARAMS_H_

#include <vector>

namespace gbv {

constexpr int kBlurRadius = 2;  // 5x5 Gaussian blur.
constexpr int kBlurSize = 2 * kBlurRadius + 1;

struct PipelineParams {
  float sigma = 1.4f;  // Gaussian standard deviation.
  int threshold = 0;   // 0 = keep gradient magnitude; >0 = binary edge map.
  std::vector<float> blur_kernel;  // kBlurSize * kBlurSize weights (sum = 1).
};

// Builds a normalized 5x5 Gaussian kernel into params->blur_kernel.
void BuildGaussianKernel(PipelineParams* params);

}  // namespace gbv

#endif  // GPU_BATCH_VISION_SRC_PIPELINE_PARAMS_H_
