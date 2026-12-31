/* Build with GNU ld --wrap=calloc to count direct native allocations. */
#include "../axon_core.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

void *__real_calloc(size_t, size_t);
static size_t calls;
void *__wrap_calloc(size_t n, size_t size) {
    calls++;
    return __real_calloc(n, size);
}

int main(void) {
    Axon net = {0};
    int shape[] = {2, 8, 1};
    double x[] = {0,0, 1,1, 1,0}, y[] = {0,0,1}, loss;
    const int steps = 100000;
    if (axon_init(&net, shape, 3, TANH, BINARY, 42) ||
        axon_train(&net, x, y, 3, 1, .001, 3, 0, NULL, &loss)) return 1;
    calls = 0;
    clock_t start = clock();
    for (int i=0; i<steps; i++) {
        if (axon_train(&net, x, y, 3, 1, .001, 3, 0, NULL, &loss)) return 1;
    }
    double seconds = (double)(clock() - start) / CLOCKS_PER_SEC;
    printf("%d warm steps, %zu calloc calls, %.3f CPU us/step, loss %.17g\n",
           steps, calls, 1e6 * seconds / steps, loss);
    axon_free(&net);
    return 0;
}
