// Copyright 2026. Command-line options.
#ifndef GPU_BATCH_VISION_SRC_OPTIONS_H_
#define GPU_BATCH_VISION_SRC_OPTIONS_H_

#include <string>

namespace gbv {

struct Options {
  int num_images = 100;       // Synthetic images to generate.
  int width = 512;            // Synthetic image width.
  int height = 512;           // Synthetic image height.
  int num_streams = 4;        // CUDA streams used by the GPU pipeline.
  float sigma = 1.4f;         // Gaussian sigma.
  int threshold = 0;          // 0 = gradient magnitude, >0 = binary edges.
  unsigned int seed = 42;     // Seed for synthetic images.
  int save_count = 4;         // How many input/output pairs to write to disk.
  std::string input_dir;      // If set, read *.pgm from here instead.
  std::string output_dir = "artifacts/output";
  std::string csv_path = "artifacts/metrics.csv";
  bool help = false;
};

// Parses argv. Returns false and fills `error` on invalid input.
bool ParseOptions(int argc, char** argv, Options* options, std::string* error);

// Returns the usage text.
std::string UsageText();

}  // namespace gbv

#endif  // GPU_BATCH_VISION_SRC_OPTIONS_H_
