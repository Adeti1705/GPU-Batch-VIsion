// Copyright 2026. Sequential CPU reference used to verify the GPU output.
#include "cpu_reference.h"

#include <algorithm>
#include <cmath>

namespace gbv {

namespace {

inline int Clamp(int v, int lo, int hi) {
  return std::min(std::max(v, lo), hi);
}

}  // namespace

Image RunCpuPipeline(const Image& input, const PipelineParams& params) {
  const int w = input.width;
  const int h = input.height;
  Image blurred;
  blurred.width = w;
  blurred.height = h;
  blurred.pixels.resize(input.size());

  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      float sum = 0.0f;
      for (int ky = -kBlurRadius; ky <= kBlurRadius; ++ky) {
        for (int kx = -kBlurRadius; kx <= kBlurRadius; ++kx) {
          const int sx = Clamp(x + kx, 0, w - 1);
          const int sy = Clamp(y + ky, 0, h - 1);
          sum += params.blur_kernel[(ky + kBlurRadius) * kBlurSize + kx +
                                    kBlurRadius] *
                 static_cast<float>(input.pixels[sy * w + sx]);
        }
      }
      blurred.pixels[y * w + x] = static_cast<uint8_t>(sum + 0.5f);
    }
  }

  Image out;
  out.width = w;
  out.height = h;
  out.pixels.resize(input.size());
  auto at = [&](int x, int y) {
    return static_cast<int>(blurred.pixels[Clamp(y, 0, h - 1) * w +
                                           Clamp(x, 0, w - 1)]);
  };
  for (int y = 0; y < h; ++y) {
    for (int x = 0; x < w; ++x) {
      const int gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2 * at(x - 1, y) +
                     2 * at(x + 1, y) - at(x - 1, y + 1) + at(x + 1, y + 1);
      const int gy = -at(x - 1, y - 1) - 2 * at(x, y - 1) - at(x + 1, y - 1) +
                     at(x - 1, y + 1) + 2 * at(x, y + 1) + at(x + 1, y + 1);
      const float mag = std::sqrt(static_cast<float>(gx * gx + gy * gy));
      int v = static_cast<int>(std::min(mag, 255.0f));
      if (params.threshold > 0) v = (v >= params.threshold) ? 255 : 0;
      out.pixels[y * w + x] = static_cast<uint8_t>(v);
    }
  }
  return out;
}

}  // namespace gbv
