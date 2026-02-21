/* Blur filter. Device code. */

#ifndef _BLUR_FILTER_KERNEL_H_
#define _BLUR_FILTER_KERNEL_H_

#include "blur_filter.h"

/* Each thread computes the blurred value for one pixel.
 * Grid is 2D: gridDim.x * blockDim.x covers columns,
 *             gridDim.y * blockDim.y covers rows.
 */
__global__ void blur_filter_kernel(const float *in, float *out, int size)
{
    /* Compute the column (x) and row (y) of the pixel this thread handles */
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;

    /* Bounds check: only valid pixels */
    if (row >= size || col >= size)
        return;

    float blur_value = 0.0f;
    int num_neighbors = 0;

    /* Accumulate neighboring pixel values within BLUR_SIZE window */
    for (int i = -BLUR_SIZE; i <= BLUR_SIZE; i++) {
        for (int j = -BLUR_SIZE; j <= BLUR_SIZE; j++) {
            int curr_row = row + i;
            int curr_col = col + j;
            /* Check boundary conditions */
            if (curr_row >= 0 && curr_row < size &&
                curr_col >= 0 && curr_col < size) {
                blur_value += in[curr_row * size + curr_col];
                num_neighbors++;
            }
        }
    }

    /* Write averaged blur value to output */
    out[row * size + col] = blur_value / num_neighbors;
}

#endif /* _BLUR_FILTER_KERNEL_H_ */
