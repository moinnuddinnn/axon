#pragma once
#include <stdint.h>
#include <stddef.h>
#define MAXL 16
#define MAXN 100000
#define MAXP 50000000
enum { AUTO = -1, BINARY, MULTI, REGRESSION };
enum { TANH, RELU, SIGMOID };
enum { AX_ADAM, AX_SGD, AX_MOMENTUM, AX_NESTEROV, AX_ADAGRAD, AX_RMSPROP, AX_ADAMW };
typedef struct {
    int kind, batch;
    double lr, clip, decay, weight_decay;
} AxOptions;

typedef struct {
    double *a, *d, *g;
    ptrdiff_t *order;
    ptrdiff_t batch, rows;
    int busy;
} AxWorkspace;

typedef struct {
    AxOptions options;
    uint64_t step;
    uint32_t frozen; /* Bit 0 covers the first dense layer, including biases. */
    double *moments; /* first moment followed by squared-gradient accumulator */

    int n, act, task;              /* n = number of layers incl. input */
    int activation[MAXL];
    double dropout[MAXL];
    int size[MAXL];
    ptrdiff_t off[MAXL], np;      /* parameter offsets and count */
    double *p;                     /* all weights and biases */
    uint64_t rng;
    AxWorkspace work;
} Axon;

void axon_clear_workspace(Axon *s);

static inline int axon_frozen(const Axon *s, int layer) {
    return (s->frozen >> (layer - 1)) & 1u;
}

static inline ptrdiff_t axon_layer_end(const Axon *s, int layer) {
    return layer + 1 == s->n ? s->np : s->off[layer + 1];
}

static inline int axon_all_frozen(const Axon *s) {
    return s->frozen == ((1u << (s->n - 1)) - 1u);
}

enum { AX_OK, AX_INVALID, AX_MEMORY, AX_STOP, AX_NUMERIC };
typedef int (*AxonProgress)(int epoch, double loss);
/* Initialize fresh storage. Release successful initializations with axon_free. */
int axon_init(Axon *s, const int *sizes, int n, int act, int task, uint64_t seed);
int axon_prepare(Axon *s, AxOptions opts, int reset);
int axon_update(Axon *s, double *gradient, ptrdiff_t count);
/* Gradient of mean loss without dropout or optimizer transforms.
   Supply a separate output array of s->np doubles, in s->p order. */
int axon_gradients(const Axon *s, const double *X, const double *y,
                   ptrdiff_t rows, double *gradient);
void axon_free(Axon *s);
/* Scratch contains sum(size) doubles. Result aliases its final layer. */
double *axon_forward(Axon *s, const double *x, double *scratch);
/* Hidden layers 1..n-2, counting the input as 0. Scratch must hold the
   input and all activations through layer. Result aliases scratch. */
double *axon_encode(Axon *s, const double *x, double *scratch, int layer);
/* Dense row-major inputs and targets. Callback epoch 0 polls for cancellation. */
int axon_train_options(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, AxOptions opts, int reset, int verbose,
               AxonProgress poll, double *result);
int axon_train(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, double lr, int batch, int verbose,
               AxonProgress poll, double *result);
void axon_initialize_weights(Axon *s, const int *he);
/* As axon_gradients, optionally also write the mean-loss gradient to dx.
   Supply rows * size[0] doubles disjoint from inputs, parameters and g. */
int axon_gradients_with_input(const Axon *s, const double *X, const double *y,
                              ptrdiff_t rows, double *g, double *dx);
/* Same as axon_gradients_with_input, with optional pre-update mean loss. */
int axon_loss_gradients(const Axon *s, const double *X, const double *y,
                        ptrdiff_t rows, double *g, double *dx, double *loss);
