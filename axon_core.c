#include "matrix.h"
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

void axon_clear_workspace(Axon *s) {
    if (!s || s->work.busy) return;
    free(s->work.a);
    free(s->work.d);
    free(s->work.g);
    free(s->work.order);
    s->work = (AxWorkspace){0};
}

/* Stage only the buffers that must grow. On failure keep the old capacity. */
static int reserve_workspace(Axon *s, ptrdiff_t batch, ptrdiff_t rows, ptrdiff_t width) {
    AxWorkspace *w = &s->work;
    double *a = NULL, *d = NULL, *g = NULL;
    ptrdiff_t *order = NULL;
    if (batch > w->batch) {
        a = ax_alloc(batch, width).data;
        d = ax_alloc(batch, width).data;
        if (!a || !d) goto failed;
    }
    if (!w->g) {
        g = calloc(s->np, sizeof(double));
        if (!g) goto failed;
    }
    if (rows > w->rows) {
        order = calloc(rows, sizeof(ptrdiff_t));
        if (!order) goto failed;
    }
    if (a) {
        free(w->a);
        free(w->d);
        w->a = a;
        w->d = d;
        w->batch = batch;
    }
    if (g) w->g = g;
    if (order) {
        free(w->order);
        w->order = order;
        w->rows = rows;
    }
    return AX_OK;
failed:
    free(a);
    free(d);
    free(g);
    free(order);
    return AX_MEMORY;
}

void axon_free(Axon *s) {
    axon_clear_workspace(s);
    free(s->moments);
    s->moments = NULL;
    free(s->p);
    s->p = NULL;
}

int axon_init(Axon *s, const int *sizes, int n, int a, int task, uint64_t seed) {
    if (!s || !sizes || n < 2 || n > MAXL || a < TANH || a > SIGMOID ||
        task < AUTO || task > REGRESSION || (task == MULTI && sizes[n-1] < 2) ||
        (task == BINARY && sizes[n-1] != 1)) return AX_INVALID;
    s->work = (AxWorkspace){0};
    s->options = (AxOptions){AX_ADAM,32,0.01,0,0,0};
    s->step = 0;
    s->frozen = 0;
    s->moments = NULL;
    s->n = n;
    s->act = a;
    s->task = task;
    for (int i = 0; i < n; ++i) {
        if (sizes[i] < 1 || sizes[i] > MAXN) return AX_INVALID;
        s->size[i] = sizes[i];
        s->activation[i] = a;
        s->dropout[i] = 0;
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
    axon_initialize_weights(s, NULL);
    return AX_OK;
}

void axon_initialize_weights(Axon *s, const int *he) {
    for (int l = 1; l < s->n; l++) {
        int in = s->size[l - 1], out = s->size[l];
        double lim = sqrt(6.0 / ((he ? he[l] : s->act == RELU) ? in : in + out));
        double *w = s->p + s->off[l];
        for (ptrdiff_t k = 0; k < (ptrdiff_t)in * out; k++)
            w[k] = (2 * rnd(s) - 1) * lim;
    }
}

/* activations of all layers live back to back in a */
/* Each layer occupies a contiguous [count, width] block. */
static double *forward_until(Axon *s, double *in, ptrdiff_t count,
                             double *logits, double *deriv, int last) {
    for (int l=1; l<=last; ++l) {
        int ni = s->size[l-1], no = s->size[l];
        AxMatrix w = ax_view(s->p + s->off[l], no, ni);
        AxMatrix out = ax_view(in + count*ni, count, no);
        AxMatrix bias = ax_view(w.data + w.rows*w.cols, 1, no);
        if (ax_matmul(out, ax_view(in,count,ni), ax_transpose(w)) ||
            ax_add(out, bias)) return NULL;
        for (ptrdiff_t r=0; r<count; ++r) {
            double *row = out.data + r*no;
            for (int j=0; j<no; ++j) {
                double z = row[j];
                if (!isfinite(z)) return NULL;
                if (l < s->n-1) {
                    int act = s->activation[l];
                    double v = act == TANH ? tanh(z) :
                               act == RELU ? fmax(z,0) : 1/(1+exp(-z));
                    double scale = 1;
                    if (deriv) {
                        double rate = axon_frozen(s, l) ? 0 : s->dropout[l];
                        if (rate) scale = rnd(s) < rate ? 0 : 1/(1-rate);
                        double slope = act == TANH ? 1-v*v :
                                       act == RELU ? (v>0) : v*(1-v);
                        deriv[r*no+j] = scale*slope;
                    }
                    row[j] = scale*v;
                } else {
                    if (logits) logits[r*no+j] = z;
                    if (s->task == BINARY) row[j] = 1/(1+exp(-z));
                }
            }
            if (l == s->n-1 && s->task == MULTI) {
                double peak = row[0], sum = 0;
                for (int j=1; j<no; ++j) peak = fmax(peak,row[j]);
                for (int j=0; j<no; ++j) sum += row[j] = exp(row[j]-peak);
                for (int j=0; j<no; ++j) row[j] /= sum;
            }
        }
        if (deriv) deriv += count*no;
        in = out.data;
    }
    return in;
}

static double *forward(Axon *s, double *in, ptrdiff_t count, double *logits, double *deriv) {
    return forward_until(s, in, count, logits, deriv, s->n - 1);
}

double *axon_encode(Axon *s, const double *x, double *a, int layer) {
    if (!s || !s->p || !x || !a || layer < 1 || layer >= s->n - 1) return NULL;
    memmove(a, x, s->size[0] * sizeof(double));
    return forward_until(s, a, 1, NULL, NULL, layer);
}

double *axon_forward(Axon *s, const double *x, double *a) {
    if (!s || !s->p || !x || !a || s->task == AUTO) return NULL;
    memmove(a, x, s->size[0]*sizeof(double));
    return forward(s, a, 1, NULL, NULL);
}

static int backward(Axon *s, double *a, double *d, double *g,
                    ptrdiff_t end, ptrdiff_t count) {
    for (int l=s->n-1; l>0; --l) {
        int ni = s->size[l-1], no = s->size[l];
        ptrdiff_t prev = end - count*ni;
        AxMatrix delta = ax_view(d+end,count,no);
        AxMatrix gw = ax_view(g+s->off[l],no,ni);
        AxMatrix gb = ax_view(gw.data+gw.rows*gw.cols,1,no);
        if (ax_matmul(gw, ax_transpose(delta), ax_view(a+prev,count,ni)) ||
            ax_colsum(gb,delta)) return AX_INVALID;
        if (l>1) {
            /* Weight gradients consumed this activation block. Reuse it
               for incoming gradients, then apply the saved slopes in d. */
            if (ax_matmul(ax_view(a+prev,count,ni),delta,
                          ax_view(s->p+s->off[l],no,ni))) return AX_INVALID;
            for (ptrdiff_t i=prev; i<end; ++i)
                d[i] *= a[i];
        }
        end = prev;
    }
    return AX_OK;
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


/* Replace logits with the derivative of the selected loss. */
static double loss_and_delta(const Axon *s, int no, const double *out,
                             const double *target, double *z) {
    double loss = 0;
    if (s->task == BINARY) {
        loss += fmax(z[0], 0) - target[0]*z[0] + log1p(exp(-fabs(z[0])));
    } else if (s->task == MULTI) {
        double max = z[0], sum = 0;
        for (int j=1; j<no; ++j) max = fmax(max, z[j]);
        for (int j=0; j<no; ++j) sum += exp(z[j]-max);
        double normalizer = log(sum);
        for (int j=0; j<no; ++j)
            if (target[j]) loss += target[j] * ((max-z[j]) + normalizer);
    } else {
        for (int j=0; j<no; ++j) {
            double error = out[j] - target[j];
            loss += error * error / no;
        }
    }

    for (int j=0; j<no; ++j) {
        double error = out[j]-target[j];
        z[j] = s->task == REGRESSION ? 2*error/no : error;
    }
    return loss;
}

int axon_train(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, double lr, int batch, int verbose,
               AxonProgress poll, double *result) {
    if (!s) return AX_INVALID;
    AxOptions opts = s->options;
    opts.lr = lr;
    opts.batch = batch;
    return axon_train_options(s,X,y,rows,epochs,opts,0,verbose,poll,result);
}

static int validate_batch(const Axon *s, const double *X, const double *y,
                          ptrdiff_t rows, int *resolved) {
    int ni = s->size[0], no = s->size[s->n - 1];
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
    *resolved = task;
    return AX_OK;
}

int axon_gradients(const Axon *s, const double *X, const double *y,
                   ptrdiff_t rows, double *g) {
    return axon_gradients_with_input(s, X, y, rows, g, NULL);
}

int axon_gradients_with_input(const Axon *s, const double *X, const double *y,
                              ptrdiff_t rows, double *g, double *dx) {
    return axon_loss_gradients(s,X,y,rows,g,dx,NULL);
}

int axon_loss_gradients(const Axon *s, const double *X, const double *y,
                        ptrdiff_t rows, double *g, double *dx, double *loss) {
    double mean = 0;
    if (!s || !s->p || !X || !y || !g || rows <= 0) return AX_INVALID;
    // Borrow weights read-only. Resolve AUTO and disable dropout on the copy.
    Axon eval = *s;
    int status = validate_batch(s, X, y, rows, &eval.task);
    if (status != AX_OK) return status;
    ptrdiff_t total = 0;
    for (int l = 0; l < s->n; ++l) {
        total += s->size[l];
        eval.dropout[l] = 0;
    }
    int ni = s->size[0], no = s->size[s->n - 1];
    double *a = ax_alloc(rows, total).data;
    double *d = ax_alloc(rows, total).data;
    if (!a || !d) { free(a); free(d); return AX_MEMORY; }
    memcpy(a, X, rows * ni * sizeof(double));
    ptrdiff_t end = rows * (total - no);
    double *out = forward(&eval, a, rows, d + end, d + rows * ni);
    if (!out) { status = AX_NUMERIC; goto done; }
    for (ptrdiff_t r = 0; r < rows; ++r) {
        double value = loss_and_delta(&eval, no, out + r*no, y + r*no, d + end + r*no);
        if (loss) mean += value / rows;
        if (!isfinite(value) || !isfinite(mean)) {
            status = AX_NUMERIC;
            goto done;
        }
    }
    if (loss) *loss = mean;
    status = backward(&eval, a, d, g, end, rows);
    if (status == AX_OK && dx) {
        /* Backward leaves the first dense layer's deltas in d after the
           input block. Propagate through its weights before freeing d. */
        int width = s->size[1];
        if (ax_matmul(ax_view(dx, rows, ni), ax_view(d + rows*ni, rows, width),
                      ax_view(s->p + s->off[1], width, ni))) {
            status = AX_INVALID;
            goto done;
        }
        for (ptrdiff_t i = 0; i < rows*ni; ++i) {
            dx[i] /= rows;
            if (!isfinite(dx[i])) { status = AX_NUMERIC; goto done; }
        }
    }
    if (status == AX_OK) {
        for (ptrdiff_t j = 0; j < s->np; ++j) {
            g[j] /= rows;
            if (!isfinite(g[j])) { status = AX_NUMERIC; break; }
        }
    }
done:
    free(a);
    free(d);
    return status;
}

int axon_train_options(Axon *s, const double *X, const double *y, ptrdiff_t rows,
               int epochs, AxOptions opts, int reset, int verbose,
               AxonProgress poll, double *result) {
    int batch = opts.batch;
    double lr = opts.lr;

    if (!s || !s->p || !X || !y || !result || rows <= 0 || epochs < 1 ||
        batch < 1 || s->work.busy || axon_all_frozen(s) || !isfinite(lr) || lr <= 0) return AX_INVALID;
    int status = AX_OK;
    double loss = 0;
    ptrdiff_t total = 0, *order = NULL;
    double *a, *d, *g;
    int ni = s->size[0], no = s->size[s->n - 1];
    for (int l = 0; l < s->n; l++) total += s->size[l];
    int task;
    status = validate_batch(s, X, y, rows, &task);
    if (status != AX_OK) return status;
    ptrdiff_t capacity = rows < batch ? rows : batch;
    status = reserve_workspace(s, capacity, rows, total);
    if (status != AX_OK) return status;
    status = axon_prepare(s,opts,reset);
    if (status != AX_OK) return status;
    s->work.busy = 1;
    a = s->work.a;
    d = s->work.d;
    g = s->work.g;
    order = s->work.order;
    s->task = task;
    for (int e = 0; e < epochs; e++) {
        for (ptrdiff_t i = 0; i < rows; i++) order[i] = i;
        for (ptrdiff_t i = rows - 1; i > 0; i--) {   /* shuffle */
            ptrdiff_t j = (ptrdiff_t)(rnd(s) * (i + 1)), tmp = order[i];
            order[i] = order[j]; order[j] = tmp;
        }
        loss = 0;
        for (ptrdiff_t start = 0; start < rows; start += batch) {
            ptrdiff_t count = rows - start < batch ? rows - start : batch;
            for (ptrdiff_t k=0; k<count; ++k)
                memcpy(a+k*ni, X+order[start+k]*ni, ni*sizeof(double));
            ptrdiff_t end = count*(total-no);
            /* The last delta block holds logits until loss evaluation. */
            double *pred = forward(s,a,count,d+end,d+count*ni);
            if (!pred) { status = AX_NUMERIC; goto done; }
            for (ptrdiff_t k=0; k<count; ++k) {
                const double *target = y+order[start+k]*no;
                double *out = pred+k*no, *z = d+end+k*no;
                loss += loss_and_delta(s, no, out, target, z);
                if (!isfinite(loss)) { status = AX_NUMERIC; goto done; }
            }
            status = backward(s,a,d,g,end,count);
            if (status != AX_OK) goto done;
            status = axon_update(s,g,count);
            if (status != AX_OK) goto done;
            if (poll && poll(0, 0)) { status = AX_STOP; goto done; }
        }
        loss /= rows;
        if (verbose && (e % (epochs / 10 ? epochs / 10 : 1) == 0 || e == epochs - 1)) {
            if (poll && poll(e+1, loss)) { status = AX_STOP; goto done; }
        }
    }
    *result = loss;
done:
    s->work.busy = 0;
    return status;
}
