# GPU Batch Vision - build file.
#   make build       Build bin/gpu_batch_vision (needs CUDA toolkit)
#   make run         Build and run with defaults
#   make clean       Remove build output
#   make test_host   Build with a CPU stub (no GPU needed) and run a smoke test
NVCC      ?= nvcc
CXX       ?= g++
# Optional: target a specific GPU, e.g. `make ARCH=sm_86`. By default nvcc's
# own default is used (PTX is JIT-compiled for newer GPUs).
ARCH      ?=
NVCCFLAGS := -O2 -std=c++17 -Isrc -Wno-deprecated-gpu-targets
ifneq ($(ARCH),)
NVCCFLAGS += -arch=$(ARCH)
endif
CXXFLAGS  := -O2 -std=c++17 -Wall -Wextra -Isrc

BIN       := bin/gpu_batch_vision
CC_SRCS   := src/main.cc src/image.cc src/options.cc src/cpu_reference.cc \
             src/pipeline_params.cc
CC_OBJS   := $(CC_SRCS:src/%.cc=build/%.o)
CU_OBJ    := build/gpu_pipeline.o

.PHONY: build run clean test_host

build: $(BIN)

$(BIN): $(CC_OBJS) $(CU_OBJ)
	@mkdir -p bin
	$(NVCC) $(NVCCFLAGS) $^ -o $@

build/%.o: src/%.cc
	@mkdir -p build
	$(CXX) $(CXXFLAGS) -c $< -o $@

$(CU_OBJ): src/gpu_pipeline.cu
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -c $< -o $@

run: build
	./$(BIN)

test_host:
	@mkdir -p bin
	$(CXX) $(CXXFLAGS) $(CC_SRCS) tests/gpu_stub.cc -o bin/host_test
	./bin/host_test --num_images 6 --width 128 --height 96 \
	    --output_dir build/test_out --csv build/test_out/metrics.csv

clean:
	rm -rf build bin
