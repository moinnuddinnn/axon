#include "axon_core.h"
#include <stdlib.h>
#include <string.h>
#include <math.h>

static double rnd(Axon *s) {        /* xorshift, uniform in [0,1) */
    uint64_t x = s->rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s->rng = x;
    return (double)(x >> 11) / 9007199254740992.0;
}

void axon_free(Axon *s) {
    free(s->p);
    s->p = NULL;
}

int axon_init(Axon *s, const int *sizes, int n, int a, int task, uint64_t seed) {
    if (!s || !sizes || n < 2 || n > MAXL || a < TANH || a > SIGMOID ||
        task < AUTO || task > REGRESSION || (task == MULTI && sizes[n-1] < 2) ||
        (task == BINARY && sizes[n-1] != 1)) return AX_INVALID;
    s->n = n;
    s->act = a;
    s->task = task;
    for (int i = 0; i < n; ++i) {
        if (sizes[i] < 1 || sizes[i] > MAXN) return AX_INVALID;
        s->size[i] = sizes[i];
    }
    s->rng = seed * 2654435761ULL + 0x9E3779B97F4A7C15ULL;
    if (!s->rng) s->rng = 1;
    s->np = 0;
    for (int l = 1; l < s->n; l++) {
        s->off[l] = s->np;
        long long add = (long long)s->size[l] * (s->size[l - 1] + 1);
        if (add > MAXP - s->np) return AX_INVALID;
        s->np += (ptrdiff_t)add;
    }
    s->p = calloc(s->np, sizeof(double));
    if (!s->p) return AX_MEMORY;
    for (int l = 1; l < s->n; l++) {
        int in = s->size[l - 1], out = s->size[l];
        double lim = sqrt(6.0 / (a == RELU ? in : in + out));
        double *w = s->p + s->off[l];
        for (ptrdiff_t k = 0; k < (ptrdiff_t)in * out; k++)
            w[k] = (2 * rnd(s) - 1) * lim;
    }
    return AX_OK;
}

/* activations of all layers live back to back in a */
static double *forward(Axon *s, const double *x, double *a, double *logits) {
    memcpy(a, x, s->size[0] * sizeof(double));
    double *in = a;
    for (int l = 1; l < s->n; l++) {
        int ni = s->size[l - 1], no = s->size[l];
        double *out = in + ni;
        const double *w = s->p + s->off[l], *b = w + (ptrdiff_t)ni * no;
        for (int j = 0; j < no; j++) {
            double z = b[j];
            for (int i = 0; i < ni; i++) z += w[(ptrdiff_t)j * ni + i] * in[i];
            if (!isfinite(z)) return NULL;
            if (l < s->n - 1)
                z = s->act == TANH ? tanh(z)
                  : s->act == RELU ? (z > 0 ? z : 0)
                  : 1 / (1 + exp(-z));
            else {
                if (logits) logits[j] = z;
                if (s->task == BINARY)
                z = 1 / (1 + exp(-z));
            }
            out[j] = z;
        }
        if (l == s->n - 1 && s->task == MULTI) {   /* softmax */
            double m = out[0], sum = 0;
            for (int j = 1; j < no; j++) if (out[j] > m) m = out[j];
            for (int j = 0; j < no; j++) sum += out[j] = exp(out[j] - m);
            for (int j = 0; j < no; j++) out[j] /= sum;
        }
        in = out;
    }
    return in;
}

double *axon_forward(Axon *s, const double *x, double *a) {
    if (!s || !s->p || !x || !a || s->task == AUTO) return NULL;
    return forward(s, x, a, NULL);
}

static void backward(Axon *s, const double *a, const double *y,
                     double *d, double *g, ptrdiff_t total) {
    ptrdiff_t end = total - s->size[s->n - 1];
    for (int j = 0; j < s->size[s->n - 1]; j++) {
        double error = a[end + j] - y[j];
        d[end + j] = s->task == REGRESSION ? 2.0 * error / s->size[s->n - 1] : error;
    }
    for (int l = s->n - 1; l > 0; l--) {
        int ni = s->size[l - 1], no = s->size[l];
        ptrdiff_t prev = end - ni;
        const double *w = s->p + s->off[l];
        double *gw = g + s->off[l], *gb = gw + (ptrdiff_t)ni * no;
        for (int j = 0; j < no; j++) {
            double dj = d[end + j];
            gb[j] += dj;
            for (int i = 0; i < ni; i++) gw[(ptrdiff_t)j * ni + i] += dj * a[prev + i];
        }
        if (l > 1)
            for (int i = 0; i < ni; i++) {
                double sum = 0, v = a[prev + i];
                for (int j = 0; j < no; j++) sum += w[(ptrdiff_t)j * ni + i] * d[end + j];
                d[prev + i] = sum * (s->act == TANH ? 1 - v * v
                                   : s->act == RELU ? (v > 0)
                                   : v * (1 - v));
            }
        end = prev;
    }
}

static int detect_task(const double *y, ptrdiff_t rows, int width) {
    for (ptrdiff_t r = 0; r < rows; r++) {
        double sum = 0;
        for (int j = 0; j < width; j++) {
            double v = y[r * width + j];
            if (v != 0 && v != 1) return REGRESSION;
            sum += v;
        }
        if (width > 1 && sum != 1) return REGRESSION;
    }
    return width > 1 ? MULTI : BINARY;
}


int axon_train(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, double lr, int batch, int verbose,
               AxonProgress poll, double *result) {
    if (!s || !s->p || !X || !y || !result || rows <= 0 || epochs < 1 ||
        batch < 1 || !isfinite(lr) || lr <= 0) return AX_INVALID;
    int status = AX_OK;
    double loss = 0;
    ptrdiff_t total = 0, *order = NULL;
    double *a, *d, *g, *m, *v;
    int ni = s->size[0], no = s->size[s->n - 1];
    for (int l = 0; l < s->n; l++) total += s->size[l];
    if (rows > PTRDIFF_MAX / ni || rows > PTRDIFF_MAX / no) return AX_INVALID;
    for (ptrdiff_t i=0; i<rows*ni; i++) if (!isfinite(X[i])) return AX_INVALID;
    for (ptrdiff_t i=0; i<rows*no; i++) if (!isfinite(y[i])) return AX_INVALID;
    int task = s->task == AUTO ? detect_task(y, rows, no) : s->task;
    if (task != REGRESSION) {
        for (ptrdiff_t r = 0; r < rows; ++r) {
            double sum = 0;
            for (int j = 0; j < no; ++j) {
                double label = y[r * no + j];
                if (label < 0 || label > 1) {
                    return AX_INVALID;
                }
                sum += label;
            }
            if (task == MULTI && fabs(sum - 1.0) > 1e-7) {
                return AX_INVALID;
            }
        }
    }
    a = calloc(total, sizeof(double));
    d = calloc(total, sizeof(double));
    g = calloc(s->np, sizeof(double));
    m = calloc(s->np, sizeof(double));
    v = calloc(s->np, sizeof(double));
    order = calloc(rows, sizeof(ptrdiff_t));
    if (!a || !d || !g || !m || !v || !order) { status = AX_MEMORY; goto done; }
    s->task = task;
    for (ptrdiff_t i = 0; i < rows; i++) order[i] = i;

    double b1 = 1, b2 = 1;
    for (int e = 0; e < epochs; e++) {
        for (ptrdiff_t i = rows - 1; i > 0; i--) {   /* shuffle */
            ptrdiff_t j = (ptrdiff_t)(rnd(s) * (i + 1)), tmp = order[i];
            order[i] = order[j]; order[j] = tmp;
        }
        loss = 0;
        for (ptrdiff_t start = 0; start < rows; start += batch) {
            ptrdiff_t count = rows - start < batch ? rows - start : batch;
            memset(g, 0, s->np * sizeof(double));
            for (ptrdiff_t k = 0; k < count; k++) {
                ptrdiff_t r = order[start + k];
                const double *target = y + r * no;
                /* Reuse delta storage for logits until backward starts. */
                double *out = forward(s, X + r * ni, a, d);
                if (!out) { status = AX_NUMERIC; goto done; }
                if (s->task == BINARY) {
                    loss += fmax(d[0], 0) - target[0]*d[0] + log1p(exp(-fabs(d[0])));
                } else if (s->task == MULTI) {
                    double max = d[0], sum = 0;
                    for (int j=1; j<no; ++j) max = fmax(max, d[j]);
                    for (int j=0; j<no; ++j) sum += exp(d[j]-max);
                    double normalizer = log(sum);
                    for (int j=0; j<no; ++j)
                        if (target[j]) loss += target[j] * ((max-d[j]) + normalizer);
                } else {
                    for (int j=0; j<no; ++j) {
                        double error = out[j] - target[j];
                        loss += error * error / no;
                    }
                }
                if (!isfinite(loss)) { status = AX_NUMERIC; goto done; }
                backward(s, a, target, d, g, total);
            }
            b1 *= 0.9; b2 *= 0.999;               /* Adam */
            for (ptrdiff_t k = 0; k < s->np; k++) {
                double gr = g[k] / count;
                m[k] = 0.9 * m[k] + 0.1 * gr;
                v[k] = 0.999 * v[k] + 0.001 * gr * gr;
                double next = s->p[k] - lr * (m[k] / (1 - b1)) / (sqrt(v[k] / (1 - b2)) + 1e-8);
                if (!isfinite(next) || !isfinite(v[k])) { status = AX_NUMERIC; goto done; }
                g[k] = next;
            }
            memcpy(s->p, g, s->np * sizeof(double));
            if (poll && poll(0, 0)) { status = AX_STOP; goto done; }
        }
        loss /= rows;
        if (verbose && (e % (epochs / 10 ? epochs / 10 : 1) == 0 || e == epochs - 1)) {
            if (poll && poll(e+1, loss)) { status = AX_STOP; goto done; }
        }
    }
    *result = loss;
done:
    free(a); free(d); free(g); free(m); free(v); free(order);
    return status;
}
