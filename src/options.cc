// Copyright 2026. Command-line options.
#include "options.h"

#include <cstdint>
#include <cstdlib>
#include <string>

namespace gbv {

namespace {

bool ParseInt(const std::string& text, int* value) {
  char* end = nullptr;
  const int64_t v = std::strtol(text.c_str(), &end, 10);
  if (end == text.c_str() || *end != '\0') return false;
  *value = static_cast<int>(v);
  return true;
}

bool ParseFloat(const std::string& text, float* value) {
  char* end = nullptr;
  const float v = std::strtof(text.c_str(), &end);
  if (end == text.c_str() || *end != '\0') return false;
  *value = v;
  return true;
}

}  // namespace

std::string UsageText() {
  return
      "Usage: gpu_batch_vision [options]\n"
      "  --num_images N    Synthetic images to generate (default 100)\n"
      "  --width W         Synthetic image width  (default 512)\n"
      "  --height H        Synthetic image height (default 512)\n"
      "  --input_dir DIR   Use all *.pgm files in DIR instead of synthetic\n"
      "  --streams S       CUDA streams (default 4; 1 = no overlap)\n"
      "  --sigma F         Gaussian sigma (default 1.4)\n"
      "  --threshold T     0 = gradient magnitude, 1-255 = binary edges\n"
      "  --seed N          Seed for synthetic images (default 42)\n"
      "  --save_count N    Input/output pairs saved as PGM (default 4)\n"
      "  --output_dir DIR  Where images are written (artifacts/output)\n"
      "  --csv FILE        Metrics CSV, appended per run\n"
      "                    (default artifacts/metrics.csv)\n"
      "  --help            Show this message\n";
}

bool ParseOptions(int argc, char** argv, Options* options,
                  std::string* error) {
  for (int i = 1; i < argc; ++i) {
    const std::string flag = argv[i];
    if (flag == "--help" || flag == "-h") {
      options->help = true;
      return true;
    }
    if (i + 1 >= argc) {
      *error = "Missing value for " + flag;
      return false;
    }
    const std::string value = argv[++i];
    int n = 0;
    bool ok = true;
    if (flag == "--num_images") {
      ok = ParseInt(value, &options->num_images);
    } else if (flag == "--width") {
      ok = ParseInt(value, &options->width);
    } else if (flag == "--height") {
      ok = ParseInt(value, &options->height);
    } else if (flag == "--streams") {
      ok = ParseInt(value, &options->num_streams);
    } else if (flag == "--threshold") {
      ok = ParseInt(value, &options->threshold);
    } else if (flag == "--save_count") {
      ok = ParseInt(value, &options->save_count);
    } else if (flag == "--seed") {
      ok = ParseInt(value, &n);
      options->seed = static_cast<unsigned int>(n);
    } else if (flag == "--sigma") {
      ok = ParseFloat(value, &options->sigma);
    } else if (flag == "--input_dir") {
      options->input_dir = value;
    } else if (flag == "--output_dir") {
      options->output_dir = value;
    } else if (flag == "--csv") {
      options->csv_path = value;
    } else {
      *error = "Unknown option " + flag;
      return false;
    }
    if (!ok) {
      *error = "Invalid value '" + value + "' for " + flag;
      return false;
    }
  }

  if (options->num_images < 1 || options->width < 8 || options->height < 8 ||
      options->num_streams < 1 || options->num_streams > 64 ||
      options->threshold < 0 || options->threshold > 255 ||
      options->sigma <= 0.0f || options->save_count < 0) {
    *error = "Option value out of range (see --help).";
    return false;
  }
  return true;
}

}  // namespace gbv
