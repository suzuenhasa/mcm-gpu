NVCC ?= $(shell which nvcc 2>/dev/null || echo /usr/local/cuda/bin/nvcc)
ARCH ?= sm_75
NVCCFLAGS = -O3 -arch=$(ARCH) -std=c++17 -Xcompiler -Wall,-Wextra,-fopenmp

all: mcm-gpu

mcm-gpu: src/mcm_gpu.cu
	$(NVCC) $(NVCCFLAGS) -o $@ $<

clean:
	rm -f mcm-gpu

.PHONY: all clean
