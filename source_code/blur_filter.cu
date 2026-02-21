/* Reference code implementing the box blur filter.

    Build and execute as follows: 
        make clean && make 
        ./blur_filter size

    Author: Naga Kandasamy
    Date modified: February 12, 2026

    Student name(s): FIXME
    Date modified: FIXME
*/

#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <math.h>
#include <sys/time.h>

/* #define DEBUG */

/* Include the kernel code */
#include "blur_filter_kernel.cu"

extern "C" void compute_gold(const image_t, image_t);
void compute_on_device(const image_t, image_t);
int check_results(const float *, const float *, int, float);
void print_image(const image_t);

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "Usage: %s size\n", argv[0]);
        fprintf(stderr, "size: Height of the image. The program assumes size x size image.\n");
        exit(EXIT_FAILURE);
    }

    /* Allocate memory for the input and output images */
    int size = atoi(argv[1]);

    fprintf(stderr, "Creating %d x %d images\n", size, size);
    image_t in, out_gold, out_gpu;
    in.size = out_gold.size = out_gpu.size = size;
    in.element = (float *)malloc(sizeof(float) * size * size);
    out_gold.element = (float *)malloc(sizeof(float) * size * size);
    out_gpu.element = (float *)malloc(sizeof(float) * size * size);
    if ((in.element == NULL) || (out_gold.element == NULL) || (out_gpu.element == NULL)) {
        perror("Malloc");
        exit(EXIT_FAILURE);
    }

    /* Populate our image with random values between [-0.5 +0.5] */
    srand(time(NULL));
    int i;
    for (i = 0; i < size * size; i++)
        in.element[i] = rand()/(float)RAND_MAX -  0.5;
  
    /* Calculate the blur on the CPU. The result is stored in out_gold. */
    struct timeval start, stop;
    fprintf(stderr, "Calculating blur on the CPU\n");
    gettimeofday(&start, NULL);
    compute_gold(in, out_gold);
    gettimeofday(&stop, NULL);
    fprintf(stderr, "CPU execution time = %fs\n",
            (float)(stop.tv_sec - start.tv_sec + (stop.tv_usec - start.tv_usec) / (float)1000000));

#ifdef DEBUG 
    print_image(in);
    print_image(out_gold);
#endif

    /* Calculate the blur on the GPU. The result is stored in out_gpu. */
    fprintf(stderr, "Calculating blur on the GPU\n");
    gettimeofday(&start, NULL);
    compute_on_device(in, out_gpu);
    gettimeofday(&stop, NULL);
    fprintf(stderr, "GPU execution time (excluding communication) = %fs\n",
            (float)(stop.tv_sec - start.tv_sec + (stop.tv_usec - start.tv_usec) / (float)1000000));

    /* Check CPU and GPU results for correctness */
    fprintf(stderr, "Checking CPU and GPU results\n");
    int num_elements = out_gold.size * out_gold.size;
    float eps = 1e-6;    /* Do not change */
    int check;
    check = check_results(out_gold.element, out_gpu.element, num_elements, eps);
    if (check == 0) 
        fprintf(stderr, "TEST PASSED\n");
    else
        fprintf(stderr, "TEST FAILED\n");
   
    /* Free data structures on the host */
    free((void *)in.element);
    free((void *)out_gold.element);
    free((void *)out_gpu.element);

    exit(EXIT_SUCCESS);
}

/* Calculate the blur on the GPU.
 *
 * Design:
 *   1. Allocate device memory for input and output images.
 *   2. Copy the input image from host to device.
 *   3. Launch blur_filter_kernel with a 2D grid/block layout where each
 *      thread maps to one pixel (row, col).
 *   4. Copy the output image from device back to host.
 *   5. Free device memory.
 *
 * Thread-to-data mapping:
 *   - blockDim = (TILE_SIZE x TILE_SIZE) threads per block (16x16 = 256 threads).
 *   - gridDim  = (ceil(size/TILE_SIZE) x ceil(size/TILE_SIZE)) blocks.
 *   - Inside the kernel: col = blockIdx.x * blockDim.x + threadIdx.x
 *                        row = blockIdx.y * blockDim.y + threadIdx.y
 */
void compute_on_device(const image_t in, image_t out)
{
    int size = in.size;
    int num_bytes = sizeof(float) * size * size;

    /* Allocate device memory */
    float *d_in, *d_out;
    cudaMalloc((void **)&d_in,  num_bytes);
    cudaMalloc((void **)&d_out, num_bytes);

    /* Copy input image to device */
    cudaMemcpy(d_in, in.element, num_bytes, cudaMemcpyHostToDevice);

    /* Set up 2D grid and block dimensions */
    int TILE_SIZE = 16;
    dim3 threads(TILE_SIZE, TILE_SIZE);
    dim3 grid((size + TILE_SIZE - 1) / TILE_SIZE,
              (size + TILE_SIZE - 1) / TILE_SIZE);

    /* Launch kernel -- time only kernel execution for speedup measurement */
    struct timeval kstart, kstop;
    gettimeofday(&kstart, NULL);
    blur_filter_kernel<<<grid, threads>>>(d_in, d_out, size);
    cudaDeviceSynchronize();
    gettimeofday(&kstop, NULL);
    fprintf(stderr, "GPU kernel execution time = %fs\n",
            (float)(kstop.tv_sec - kstart.tv_sec +
                    (kstop.tv_usec - kstart.tv_usec) / (float)1000000));

    /* Copy output image back to host */
    cudaMemcpy(out.element, d_out, num_bytes, cudaMemcpyDeviceToHost);

    /* Free device memory */
    cudaFree(d_in);
    cudaFree(d_out);
}

/* Check correctness of results */
int check_results(const float *pix1, const float *pix2, int num_elements, float eps) 
{
    int i;
    for (i = 0; i < num_elements; i++)
        if (fabsf((pix1[i] - pix2[i])/pix1[i]) > eps) 
            return -1;
    
    return 0;
}

/* Print out the image contents */
void print_image(const image_t img)
{
    int i, j;
    float val;
    for (i = 0; i < img.size; i++) {
        for (j = 0; j < img.size; j++) {
            val = img.element[i * img.size + j];
            printf("%0.4f ", val);
        }
        printf("\n");
    }

    printf("\n");
}
