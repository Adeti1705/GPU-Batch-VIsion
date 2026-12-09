// Copyright 2026. Simple 8-bit grayscale image type and PGM file I/O.
#include "image.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

namespace gbv {

namespace {

// Reads the next whitespace-separated header token, skipping '#' comments.
bool NextToken(std::istream& in, std::string* token) {
  token->clear();
  char c;
  while (in.get(c)) {
    if (c == '#') {
      std::string ignored;
      std::getline(in, ignored);
    } else if (!std::isspace(static_cast<unsigned char>(c))) {
      token->push_back(c);
      break;
    }
  }
  while (in.get(c)) {
    if (std::isspace(static_cast<unsigned char>(c))) break;
    token->push_back(c);
  }
  return !token->empty();
}

}  // namespace

bool ReadPgm(const std::string& path, Image* image) {
  std::ifstream in(path, std::ios::binary);
  if (!in) return false;
  std::string magic, w, h, maxval;
  if (!NextToken(in, &magic) || magic != "P5") return false;
  if (!NextToken(in, &w) || !NextToken(in, &h) || !NextToken(in, &maxval)) {
    return false;
  }
  const int width = std::atoi(w.c_str());
  const int height = std::atoi(h.c_str());
  if (width <= 0 || height <= 0 || std::atoi(maxval.c_str()) != 255) {
    return false;
  }
  image->width = width;
  image->height = height;
  image->pixels.resize(image->size());
  in.read(reinterpret_cast<char*>(image->pixels.data()), image->size());
  return static_cast<size_t>(in.gcount()) == image->size();
}

bool WritePgm(const std::string& path, const Image& image) {
  std::ofstream out(path, std::ios::binary);
  if (!out) return false;
  out << "P5\n" << image.width << " " << image.height << "\n255\n";
  out.write(reinterpret_cast<const char*>(image.pixels.data()), image.size());
  return static_cast<bool>(out);
}

std::vector<std::string> ListPgmFiles(const std::string& dir) {
  std::vector<std::string> files;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.is_regular_file() && entry.path().extension() == ".pgm") {
      files.push_back(entry.path().string());
    }
  }
  std::sort(files.begin(), files.end());
  return files;
}

Image MakeSyntheticImage(int width, int height, uint32_t seed) {
  Image img;
  img.width = width;
  img.height = height;
  img.pixels.assign(img.size(), 0);

  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> unit(0.0f, 1.0f);
  std::normal_distribution<float> noise(0.0f, 6.0f);

  // Smooth diagonal gradient background.
  const float base = 40.0f + 60.0f * unit(rng);
  std::vector<float> canvas(img.size());
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < width; ++x) {
      canvas[y * width + x] =
          base + 50.0f * (static_cast<float>(x + y) / (width + height));
    }
  }

  // Random filled rectangles and circles give the edge detector real edges.
  const int num_shapes = 6 + static_cast<int>(unit(rng) * 6);
  for (int s = 0; s < num_shapes; ++s) {
    const float value = 255.0f * unit(rng);
    const int cx = static_cast<int>(unit(rng) * width);
    const int cy = static_cast<int>(unit(rng) * height);
    const int r = 8 + static_cast<int>(unit(rng) * std::min(width, height) / 5);
    const bool circle = unit(rng) < 0.5f;
    for (int y = std::max(0, cy - r); y < std::min(height, cy + r); ++y) {
      for (int x = std::max(0, cx - r); x < std::min(width, cx + r); ++x) {
        const float dx = static_cast<float>(x - cx);
        const float dy = static_cast<float>(y - cy);
        if (!circle || dx * dx + dy * dy <= static_cast<float>(r * r)) {
          canvas[y * width + x] = value;
        }
      }
    }
  }

  for (size_t i = 0; i < img.size(); ++i) {
    const float v = canvas[i] + noise(rng);
    img.pixels[i] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
  }
  return img;
}

}  // namespace gbv
