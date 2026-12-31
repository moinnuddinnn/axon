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
int main(void) {
    assert(run(0)==AX_OK);
    int sites = calls;
    for (int i=1;i<=sites;i++) assert(run(i)==AX_MEMORY);
    for (int i=0;i<1000;i++) assert(run(0)==AX_OK);
    printf("1000 cycles and %d allocation failures balanced\n",sites);
}
