// Copyright 2026. Simple 8-bit grayscale image type and PGM file I/O.
#ifndef GPU_BATCH_VISION_SRC_IMAGE_H_
#define GPU_BATCH_VISION_SRC_IMAGE_H_

#include <cstdint>
#include <string>
#include <vector>

namespace gbv {

struct Image {
  int width = 0;
  int height = 0;
  std::vector<uint8_t> pixels;  // Row-major, width * height bytes.

  size_t size() const { return static_cast<size_t>(width) * height; }
};

// Reads a binary PGM (P5, maxval 255). Returns false on any error.
bool ReadPgm(const std::string& path, Image* image);

// Writes a binary PGM (P5). Returns false on any error.
bool WritePgm(const std::string& path, const Image& image);

// Returns all *.pgm files in `dir`, sorted by name.
std::vector<std::string> ListPgmFiles(const std::string& dir);

// Creates a deterministic synthetic test image (gradient, shapes, noise).
Image MakeSyntheticImage(int width, int height, uint32_t seed);

}  // namespace gbv

#endif  // GPU_BATCH_VISION_SRC_IMAGE_H_
