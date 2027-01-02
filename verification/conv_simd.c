#include "conv2d.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

int ref_forward(AxTensor, AxTensor, AxTensor, const AxTensor *, AxConv2D);
static size_t cases, outputs, vector_cases;

static int compare(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void run(size_t n, size_t channels, size_t h, size_t width, size_t filters,
                size_t k, AxConv2D cfg, int bias, int timing) {
    AxTensor x = ax_tensor_alloc(4, (size_t[]){n,channels,h,width});
    AxTensor w = ax_tensor_alloc(4, (size_t[]){filters,channels,3,k});
    AxTensor b = ax_tensor_alloc(1, &filters);
    size_t shape[4];
    assert(b.data && !ax_conv2d_shape(x,w,cfg,shape));
    AxTensor a = ax_tensor_alloc(4, shape), y = ax_tensor_alloc(4, shape);
    assert(a.data && y.data);
    for (size_t i=0; i<x.count; i++) x.data[i] = ((int)(i*37%101)-50)/29.0;
    for (size_t i=0; i<w.count; i++) w.data[i] = ((int)(i*13%43)-21)/17.0;
    for (size_t i=0; i<b.count; i++) b.data[i] = (i+1)/7.0;
    const AxTensor *bp = bias ? &b : NULL;
    assert(!ref_forward(a,x,w,bp,cfg));
    assert(!ax_conv2d_forward(y,x,w,bp,cfg));
    assert(!memcmp(a.data,y.data,a.count*sizeof(double)));
    size_t cols = ax_conv2d_simd_columns(width,k,cfg), expected = 0;
#if !defined(AXON_SCALAR) && defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (__builtin_cpu_supports("avx2") && cfg.stride_w <= 2)
        for (size_t z=0; z<shape[3]; ++z) {
            size_t start = z*cfg.stride_w;
            expected += start >= cfg.pad_w && start+k <= width+cfg.pad_w;
        }
#endif
    assert(cols == expected/4*4);
    cases++;
    outputs += a.count;
    vector_cases += cols != 0;
    if (timing) {
        double ms[2][7];
        for (int trial=0; trial<7; ++trial)
            for (int j=0; j<2; ++j) {
                int path = (trial+j)%2;
                clock_t start = clock();
                for (int r=0; r<10; ++r) {
                    int rc = path ? ax_conv2d_forward(y,x,w,bp,cfg)
                                  : ref_forward(a,x,w,bp,cfg);
                    assert(!rc);
                }
                ms[path][trial] = 100.0*(clock()-start)/CLOCKS_PER_SEC;
            }
        for (int i=0; i<2; i++) qsort(ms[i],7,sizeof(double),compare);
        printf("%zux%zux%zux%zu -> %zu stride %zu SIMD %zu/%zu scalar %.3f ms dispatch %.3f ms %.2fx\n",
               n,channels,h,width,filters,cfg.stride_w,cols,shape[3],
               ms[0][3],ms[1][3],ms[0][3]/ms[1][3]);
    }
    free(x.data); free(w.data); free(b.data); free(a.data); free(y.data);
}

int main(int argc, char **argv) {
    (void)argv;
    for (size_t width=1; width<=35; width++)
    for (size_t pad=0; pad<=3; pad++)
    for (size_t k=1; k<=7 && k<=width+2*pad; k++)
    for (size_t s=1; s<=3; s++)
    for (int bias=0; bias<=1; bias++)
        run(2,2,5,width,3,k,(AxConv2D){1+k%2,s,width%3,pad},bias,0);
    printf("%zu bitwise matches across %zu cases (%zu using SIMD)\n",outputs,cases,vector_cases);
    if (argc == 1) {
        run(8,1,28,28,16,3,(AxConv2D){1,1,1,1},1,1);
        run(8,1,28,28,16,3,(AxConv2D){2,2,1,1},1,1);
        run(4,16,14,14,32,3,(AxConv2D){1,1,1,1},1,1);
    }
    return 0;
}
