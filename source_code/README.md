# Box Blur Filter — CUDA Implementation

**Course:** ECE, Drexel University  
**Assignment:** Box Blur Filter Implementation in CUDA  
**Author(s):** FIXME  
**Date:** February 2026

---

## Overview

This program implements a parallel box blur filter using CUDA. Each GPU thread computes the blurred output value for one pixel of the image by averaging its neighbors within a window of half-width `BLUR_SIZE`. The GPU result is verified against a serial CPU reference implementation.

---

## Files

| File | Description |
|---|---|
| `blur_filter.cu` | Main host code: image setup, CPU/GPU timing, result checking |
| `blur_filter_kernel.cu` | CUDA device kernel (`blur_filter_kernel`) |
| `blur_filter_gold.cpp` | Serial CPU reference implementation |
| `blur_filter.h` | Shared header: `image_t` struct, `BLUR_SIZE` define |
| `Makefile` | Build configuration |
| `README.md` | This file |

---

## Requirements

- **Machine:** `xunil-05` (or any machine with a CUDA-capable NVIDIA GPU, Turing architecture or newer)
- **CUDA Toolkit:** 10.1 or later (default path assumed: `/usr/local/cuda-10.1`)
- **Compiler:** `g++` (used as the host compiler via `nvcc -ccbin g++`)

Verify that `nvcc` is available:

```bash
/usr/local/cuda-10.1/bin/nvcc --version
```

If CUDA is installed at a different path, edit the `CUDA_PATH` variable at the top of the `Makefile` accordingly.

---

## How to Compile

From the directory containing all source files, run:

```bash
make clean && make
```

This will:
1. Remove any previously compiled binary (`blur_filter`).
2. Compile `blur_filter.cu`, `blur_filter_gold.cpp`, and the included `blur_filter_kernel.cu` using `nvcc`.
3. Produce the executable `./blur_filter`.

---

## How to Run

```bash
./blur_filter <size>
```

- `<size>` — the height (and width) of the square image to generate, in pixels.

**Examples:**

```bash
./blur_filter 512       # 512 x 512 image
./blur_filter 4096      # 4096 x 4096 image
./blur_filter 8192      # 8192 x 8192 image
```

The program will:
1. Allocate and populate a `size × size` image with random float values in `[-0.5, +0.5]`.
2. Compute the blur on the **CPU** (serial reference) and report its execution time.
3. Compute the blur on the **GPU** and report both total time and pure kernel execution time.
4. Compare the CPU and GPU outputs element-wise (tolerance `eps = 1e-6`).
5. Print `TEST PASSED` or `TEST FAILED`.

**Example output:**

```
Creating 512 x 512 images
Calculating blur on the CPU
CPU execution time = 0.012453s
Calculating blur on the GPU
GPU kernel execution time = 0.000187s
GPU execution time (excluding communication) = 0.000201s
Checking CPU and GPU results
TEST PASSED
```

---

## Enabling Debug Output

To print the raw pixel values of the input and CPU output images, uncomment the `#define DEBUG` line near the top of `blur_filter.cu`:

```c
#define DEBUG
```

Then recompile with `make clean && make`. This is only practical for very small image sizes (e.g., 8 or 16).

---

## Implementation Notes

### Kernel design (`blur_filter_kernel.cu`)

Each CUDA thread is assigned one output pixel. The thread computes its `(row, col)` from its 2D block and thread indices:

```cuda
int col = blockIdx.x * blockDim.x + threadIdx.x;
int row = blockIdx.y * blockDim.y + threadIdx.y;
```

It then iterates over the `(2·BLUR_SIZE+1) × (2·BLUR_SIZE+1)` neighborhood, skipping out-of-bounds neighbors (boundary handling), and writes the averaged value to the output array.

### Thread/block configuration (`compute_on_device` in `blur_filter.cu`)

```
Block size: 16 × 16 threads  (256 threads per block)
Grid size:  ceil(size/16) × ceil(size/16) blocks
```

This 2D layout maps naturally onto the 2D image. Threads whose `(row, col)` falls outside the image bounds return immediately.

### Memory

Only GPU global memory is used (no shared memory), as permitted by the assignment specification. Data flow:

```
Host input  --cudaMemcpy H→D-->  d_in
                                   |
                            blur_filter_kernel
                                   |
Host output <--cudaMemcpy D→H--  d_out
```

Speedup numbers reported in the report exclude H↔D communication time; only pure kernel execution time is used.

---

## Reporting Speedup

To measure speedup, run the program at the two required sizes and record the CPU and GPU kernel times printed to `stderr`:

```bash
./blur_filter 4096
./blur_filter 8192
```

Speedup is calculated as:

```
Speedup = CPU execution time / GPU kernel execution time
```
