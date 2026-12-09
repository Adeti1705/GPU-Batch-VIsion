// Copyright 2026. GPU batch image-processing capstone: entry point.
//
// Generates (or loads) a batch of grayscale images, runs Gaussian blur +
// Sobel edge detection on the CPU and on the GPU, verifies the results match,
// prints timings, saves sample images and appends a row to a metrics CSV.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>
#include <utility>
#include <vector>

#include "cpu_reference.h"
#include "gpu_pipeline.h"
#include "image.h"
#include "options.h"
#include "pipeline_params.h"

namespace {

using gbv::Image;

struct Verification {
  int max_abs_diff = 0;
  size_t mismatched_pixels = 0;  // Pixels differing by more than 1.
  size_t total_pixels = 0;
  bool passed = false;
};

// GPU and CPU may round differently by 1 level (fused multiply-add), so a
// difference of <= 1 is accepted. In binary-edge mode such a 1-level
// difference can flip a pixel, so up to 0.01% mismatches are tolerated.
Verification Compare(const std::vector<Image>& cpu,
                     const std::vector<Image>& gpu) {
  Verification v;
  for (size_t i = 0; i < cpu.size(); ++i) {
    for (size_t p = 0; p < cpu[i].size(); ++p) {
      const int d = std::abs(static_cast<int>(cpu[i].pixels[p]) -
                             static_cast<int>(gpu[i].pixels[p]));
      v.max_abs_diff = std::max(v.max_abs_diff, d);
      if (d > 1) ++v.mismatched_pixels;
    }
    v.total_pixels += cpu[i].size();
  }
  v.passed = static_cast<double>(v.mismatched_pixels) <=
             1e-4 * static_cast<double>(v.total_pixels);
  return v;
}

bool LoadInputs(const gbv::Options& opt, std::vector<Image>* images) {
  if (opt.input_dir.empty()) {
    for (int i = 0; i < opt.num_images; ++i) {
      images->push_back(
          gbv::MakeSyntheticImage(opt.width, opt.height, opt.seed + i));
    }
    return true;
  }
  for (const std::string& path : gbv::ListPgmFiles(opt.input_dir)) {
    Image img;
    if (!gbv::ReadPgm(path, &img)) {
      std::fprintf(stderr, "Skipping unreadable PGM: %s\n", path.c_str());
      continue;
    }
    images->push_back(std::move(img));
  }
  return !images->empty();
}

void SaveSamples(const gbv::Options& opt, const std::vector<Image>& inputs,
                 const std::vector<Image>& outputs) {
  std::filesystem::create_directories(opt.output_dir);
  const size_t n = std::min(inputs.size(), static_cast<size_t>(opt.save_count));
  for (size_t i = 0; i < n; ++i) {
    char name[64];
    std::snprintf(name, sizeof(name), "/image_%04zu_input.pgm", i);
    gbv::WritePgm(opt.output_dir + name, inputs[i]);
    std::snprintf(name, sizeof(name), "/image_%04zu_edges.pgm", i);
    gbv::WritePgm(opt.output_dir + name, outputs[i]);
  }
  std::printf("Saved %zu input/output pairs to %s/\n", n,
              opt.output_dir.c_str());
}

void AppendCsv(const gbv::Options& opt, const gbv::GpuInfo& gpu,
               size_t num_images, double megapixels, double cpu_ms,
               double gpu_ms, const Verification& v) {
  const std::filesystem::path path(opt.csv_path);
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path());
  }
  const bool new_file = !std::filesystem::exists(path);
  std::ofstream csv(opt.csv_path, std::ios::app);
  if (new_file) {
    csv << "device,num_images,megapixels,streams,threshold,cpu_ms,gpu_ms,"
           "speedup,gpu_images_per_sec,max_abs_diff,mismatched_pixels,"
           "verified\n";
  }
  csv << '"' << gpu.name << '"' << ',' << num_images << ',' << megapixels
      << ',' << opt.num_streams << ',' << opt.threshold << ',' << cpu_ms
      << ',' << gpu_ms << ',' << cpu_ms / gpu_ms << ','
      << num_images / (gpu_ms / 1000.0) << ',' << v.max_abs_diff << ','
      << v.mismatched_pixels << ',' << (v.passed ? "PASS" : "FAIL") << '\n';
}

}  // namespace

int main(int argc, char** argv) {
  gbv::Options opt;
  std::string error;
  if (!gbv::ParseOptions(argc, argv, &opt, &error)) {
    std::fprintf(stderr, "Error: %s\n\n%s", error.c_str(),
                 gbv::UsageText().c_str());
    return 2;
  }
  if (opt.help) {
    std::printf("%s", gbv::UsageText().c_str());
    return 0;
  }

  gbv::GpuInfo gpu;
  if (!gbv::QueryGpu(&gpu, &error)) {
    std::fprintf(stderr, "GPU error: %s\n", error.c_str());
    return 3;
  }
  std::printf("=== GPU Batch Vision (Gaussian blur + Sobel edges) ===\n");
  std::printf("Device: %s (compute %d.%d, %d SMs, %.1f GiB)\n",
              gpu.name.c_str(), gpu.compute_major, gpu.compute_minor,
              gpu.multiprocessors,
              gpu.global_mem_bytes / (1024.0 * 1024.0 * 1024.0));

  std::vector<Image> inputs;
  if (!LoadInputs(opt, &inputs)) {
    std::fprintf(stderr, "No input images found in '%s'.\n",
                 opt.input_dir.c_str());
    return 4;
  }
  double megapixels = 0.0;
  for (const Image& img : inputs) megapixels += img.size() / 1.0e6;
  std::printf("Batch: %zu images (%.2f megapixels total), %d stream(s), "
              "sigma=%.2f, threshold=%d\n",
              inputs.size(), megapixels, opt.num_streams, opt.sigma,
              opt.threshold);

  gbv::PipelineParams params;
  params.sigma = opt.sigma;
  params.threshold = opt.threshold;
  gbv::BuildGaussianKernel(&params);

  // CPU reference.
  std::vector<Image> cpu_out;
  cpu_out.reserve(inputs.size());
  const auto t0 = std::chrono::steady_clock::now();
  for (const Image& img : inputs) {
    cpu_out.push_back(gbv::RunCpuPipeline(img, params));
  }
  const auto t1 = std::chrono::steady_clock::now();
  const double cpu_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  std::printf("CPU  (1 thread)   : %10.2f ms\n", cpu_ms);

  // GPU.
  std::vector<Image> gpu_out;
  gbv::GpuTimings timings;
  if (!gbv::RunGpuPipeline(inputs, params, opt.num_streams, &gpu_out,
                           &timings, &error)) {
    std::fprintf(stderr, "GPU pipeline failed: %s\n", error.c_str());
    return 5;
  }
  const double gpu_ms = timings.total_ms;
  std::printf("GPU  (%d stream%s)%*s: %10.2f ms  (copies + kernels)\n",
              opt.num_streams, opt.num_streams == 1 ? " " : "s",
              opt.num_streams < 10 ? 2 : 1, "", gpu_ms);
  std::printf("Speedup           : %10.2fx\n", cpu_ms / gpu_ms);
  std::printf("GPU throughput    : %10.1f images/s\n",
              inputs.size() / (gpu_ms / 1000.0));

  const Verification v = Compare(cpu_out, gpu_out);
  std::printf("Verification      : max |CPU-GPU| = %d, pixels off by >1: "
              "%zu of %zu -> %s\n",
              v.max_abs_diff, v.mismatched_pixels, v.total_pixels,
              v.passed ? "PASS" : "FAIL");

  SaveSamples(opt, inputs, gpu_out);
  AppendCsv(opt, gpu, inputs.size(), megapixels, cpu_ms, gpu_ms, v);
  std::printf("Metrics appended to %s\n", opt.csv_path.c_str());
  return v.passed ? 0 : 1;
}
