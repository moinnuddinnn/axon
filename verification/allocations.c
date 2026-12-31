/* Linux linker instrumentation. Only directly linked calloc/free calls count. */
#include "../axon_core.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

void *__real_calloc(size_t,size_t);
void __real_free(void *);
static int active, calls, fail_at;
void *__wrap_calloc(size_t n, size_t size) {
    if (++calls == fail_at) return NULL;
    void *p = __real_calloc(n,size);
    if (p) active++;
    return p;
}
void __wrap_free(void *p) {
    if (p) { assert(active > 0); active--; }
    __real_free(p);
}
static int run(int failure) {
    calls = 0;
    fail_at = failure;
    Axon model = {0};
    int shape[] = {2,8,1};
    double x[] = {0,0,1,1,1,0}, y[] = {0,0,1}, loss;
    int rc = axon_init(&model,shape,3,TANH,BINARY,42);
    double gradient[33];
    if (rc == AX_OK) rc = axon_gradients(&model,x,y,3,gradient);
    for (int k=AX_ADAM; rc==AX_OK && k<=AX_ADAMW; k++) {
        AxOptions opt = {k,2,.01,1,.01,0};
        rc = axon_train_options(&model,x,y,3,2,opt,1,0,NULL,&loss);
    }
    axon_free(&model);
    assert(active == 0);
    return rc;
}
static void growth(void) {
    Axon net = {0};
    int shape[] = {2,8,1};
    double x[] = {0,0,1,1,1,0}, y[] = {0,0,1}, loss;
    calls = fail_at = 0;
    assert(axon_init(&net,shape,3,TANH,BINARY,42)==AX_OK);
    assert(axon_train(&net,x,y,1,1,.01,1,0,NULL,&loss)==AX_OK);
    for (int i=1; i<=3; ++i) {
        int live = active;
        uint64_t step = net.step, rng = net.rng;
        fail_at = calls+i;
        assert(axon_train(&net,x,y,3,1,.01,3,0,NULL,&loss)==AX_MEMORY);
        assert(active==live && net.step==step && net.rng==rng);
        int before = calls;
        assert(axon_train(&net,x,y,1,1,.01,1,0,NULL,&loss)==AX_OK);
        assert(calls==before);
    }
    assert(axon_train(&net,x,y,3,1,.01,3,0,NULL,&loss)==AX_OK);
    int before = calls;
    for (int i=0; i<1000; ++i)
        assert(axon_train(&net,x,y,3,1,.01,1+i%3,0,NULL,&loss)==AX_OK);
    assert(calls==before);
    axon_clear_workspace(&net);
    assert(active==2); /* weights and optimizer */
    axon_free(&net);
    assert(!active);
}

int main(void) {
    growth();
    assert(run(0)==AX_OK);
    int sites = calls;
    for (int i=1;i<=sites;i++) assert(run(i)==AX_MEMORY);
    for (int i=0;i<1000;i++) assert(run(0)==AX_OK);
    printf("1000 cycles and %d allocation failures balanced\n",sites);
}
