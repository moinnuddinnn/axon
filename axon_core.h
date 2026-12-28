#pragma once
#include <stdint.h>
#include <stddef.h>
#define MAXL 16
#define MAXN 100000
#define MAXP 50000000
enum { AUTO = -1, BINARY, MULTI, REGRESSION };
enum { TANH, RELU, SIGMOID };
typedef struct {
    int n, act, task;              /* n = number of layers incl. input */
    int activation[MAXL];
    double dropout[MAXL];
    int size[MAXL];
    ptrdiff_t off[MAXL], np;      /* parameter offsets and count */
    double *p;                     /* all weights and biases */
    uint64_t rng;
} Axon;

enum { AX_OK, AX_INVALID, AX_MEMORY, AX_STOP, AX_NUMERIC };
typedef int (*AxonProgress)(int epoch, double loss);
/* Initialize fresh storage. Release successful initializations with axon_free. */
int axon_init(Axon *s, const int *sizes, int n, int act, int task, uint64_t seed);
void axon_free(Axon *s);
/* Scratch contains sum(size) doubles. Result aliases its final layer. */
double *axon_forward(Axon *s, const double *x, double *scratch);
/* Dense row-major inputs and targets. Callback epoch 0 polls for cancellation. */
int axon_train(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, double lr, int batch, int verbose,
               AxonProgress poll, double *result);
void axon_initialize_weights(Axon *s, const int *he);
