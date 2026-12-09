// Copyright 2026. Parameters and shared helpers for the image pipeline.
#include "pipeline_params.h"

#include <cmath>

namespace gbv {

void BuildGaussianKernel(PipelineParams* params) {
  params->blur_kernel.assign(kBlurSize * kBlurSize, 0.0f);
  float sum = 0.0f;
  for (int y = -kBlurRadius; y <= kBlurRadius; ++y) {
    for (int x = -kBlurRadius; x <= kBlurRadius; ++x) {
      const float v = std::exp(-(x * x + y * y) /
                               (2.0f * params->sigma * params->sigma));
      params->blur_kernel[(y + kBlurRadius) * kBlurSize + x + kBlurRadius] = v;
      sum += v;
    }
  }
  for (float& v : params->blur_kernel) v /= sum;
}

}  // namespace gbv
