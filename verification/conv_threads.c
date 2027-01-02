#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>

/* Count launches from the caller and inject failure after one worker. */
static int launches, fail_after = -1;
static int launch(pthread_t *id, const pthread_attr_t *attr,
                  void *(*entry)(void *), void *arg) {
    if (launches == fail_after) return EAGAIN;
    int ret = pthread_create(id, attr, entry, arg);
    if (!ret) ++launches;
    return ret;
}
#define pthread_create launch
#include "../conv2d.c"

static double now(void) {
    struct timespec t;
    assert(!clock_gettime(CLOCK_MONOTONIC, &t));
    return t.tv_sec + t.tv_nsec * 1e-9;
}

static void check(size_t stride, size_t batch, int timing) {
    AxTensor x = ax_tensor_alloc(4, (size_t[]){batch,8,31,33});
    AxTensor w = ax_tensor_alloc(4, (size_t[]){13,8,3,3});
    AxTensor b = ax_tensor_alloc(1, w.shape);
    const AxTensor *bias = stride == 1 ? &b : NULL;
    AxConv2D cfg = {stride,stride,1,1};
    size_t shape[4];
    assert(b.data && !ax_conv2d_shape(x,w,cfg,shape));
    AxTensor ref = ax_tensor_alloc(4,shape), out = ax_tensor_alloc(4,shape);
    assert(ref.data && out.data);
    for (size_t i=0; i<x.count; ++i) x.data[i] = (i%97)/19.0;
    for (size_t i=0; i<w.count; ++i) w.data[i] = ((int)(i%31)-15)/7.0;
    for (size_t i=0; i<b.count; ++i) b.data[i] = i/11.0;
    assert(!unsetenv("AXON_NUM_THREADS"));
    launches = 0;
    assert(!ax_conv2d_forward(ref,x,w,bias,cfg) && launches == 0);
    const char *values[] = {"1","2","4","3","0","33","2x","-1","","4"};
    int workers[] = {0,1,3,2,0,0,0,0,0,1};
    for (size_t i=0; i<sizeof values/sizeof *values; ++i) {
        assert(!setenv("AXON_NUM_THREADS",values[i],1));
        fail_after = i == 9 ? 1 : -1;
        launches = 0;
        assert(team_size(2,10,9) == 1);
        memset(out.data,0xff,out.count*sizeof(double));
        assert(!ax_conv2d_forward(out,x,w,bias,cfg));
        assert(launches == (stride == 2 && batch == 5 ? 0 : workers[i]));
        assert(!memcmp(ref.data,out.data,out.count*sizeof(double)));
    }
    fail_after = -1;
    puts("Parity and partial launch fallback passed");
    if (timing) {
        double base = 0;
        for (int i=0; i<3; ++i) {
            assert(!setenv("AXON_NUM_THREADS",values[i],1));
            assert(!ax_conv2d_forward(out,x,w,bias,cfg));
            double samples[7];
            for (int j=0; j<7; ++j) {
                double start = now();
                for (int k=0; k<10; ++k) assert(!ax_conv2d_forward(out,x,w,bias,cfg));
                double ms = (now()-start)*100;
                int pos = j;
                while (pos && samples[pos-1] > ms) {
                    samples[pos] = samples[pos-1];
                    --pos;
                }
                samples[pos] = ms;
            }
            if (!i) base = samples[3];
            printf("stride %zu requested %s active %zu %.3f ms %.2fx\n",stride,values[i],team_size(batch*13,out.count,w.stride[0]),samples[3],base/samples[3]);
        }
    }
    free(x.data); free(w.data); free(b.data); free(ref.data); free(out.data);
}

int main(int argc, char **argv) {
    (void)argv;
    check(1,5,argc == 1);
    check(2,17,0);
    check(2,5,argc == 1);
    return 0;
}
