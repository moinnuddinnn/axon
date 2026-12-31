#include "axon_core.h"
#include <math.h>
#include <stdlib.h>

int axon_prepare(Axon *s, AxOptions o, int reset) {
    if (!s || !s->p || o.kind < AX_ADAM || o.kind > AX_ADAMW ||
        o.batch < 1 || !isfinite(o.lr) || o.lr <= 0 ||
        !isfinite(o.clip) || o.clip < 0 || !isfinite(o.decay) || o.decay < 0 ||
        !isfinite(o.weight_decay) || o.weight_decay < 0 ||
        (o.kind != AX_ADAMW && o.weight_decay != 0)) return AX_INVALID;
    if (!s->moments || reset || o.kind != s->options.kind) {
        double *state = calloc((size_t)s->np, 2*sizeof(double));
        if (!state) return AX_MEMORY;
        free(s->moments);
        s->moments = state;
        s->step = 0;
    }
    s->options = o;
    return AX_OK;
}

/* Validate the whole step before committing either weights or moments. */
int axon_update(Axon *s, double *g, ptrdiff_t count) {
    if (!s || !s->moments || !g || count < 1) return AX_INVALID;
    if (axon_all_frozen(s)) return AX_INVALID;
    if (s->step == UINT64_MAX) return AX_NUMERIC;
    AxOptions o = s->options;
    double lr = o.lr / (1 + o.decay*s->step);
    if (!(lr > 0)) return AX_NUMERIC;
    double norm = 0;
    for (int l=1; l<s->n; ++l) {
        if (axon_frozen(s, l)) continue;
        ptrdiff_t end = axon_layer_end(s, l);
        for (ptrdiff_t i=s->off[l]; i<end; ++i) {
            g[i] /= count;
            if (!isfinite(g[i])) return AX_NUMERIC;
            if (o.clip) norm = hypot(norm,g[i]);
        }
    }
    if (!isfinite(norm)) return AX_NUMERIC;
    double scale = o.clip && norm > o.clip ? o.clip/norm : 1;
    double c1 = 1-pow(.9,s->step+1), c2 = 1-pow(.999,s->step+1);
    double *first = s->moments, *second = first+s->np;
    for (int commit=0; commit<2; ++commit) {
        for (int l=1; l<s->n; ++l) {
            if (axon_frozen(s, l)) continue;
            ptrdiff_t end = axon_layer_end(s, l);
            for (ptrdiff_t i=s->off[l]; i<end; ++i) {
                double x = g[i]*scale, m = first[i], v = second[i], update = x;
                switch (o.kind) {
                case AX_SGD: break;
                case AX_MOMENTUM:
                case AX_NESTEROV:
                    m = .9*m+x;
                    update = o.kind == AX_MOMENTUM ? m : x+.9*m;
                    break;
                case AX_ADAGRAD:
                    v += x*x;
                    update = x/(sqrt(v)+1e-8);
                    break;
                case AX_RMSPROP:
                    v = .99*v+.01*x*x;
                    update = x/(sqrt(v)+1e-8);
                    break;
                case AX_ADAM:
                case AX_ADAMW:
                    m = .9*m+.1*x;
                    v = .999*v+.001*x*x;
                    update = (m/c1)/(sqrt(v/c2)+1e-8) + o.weight_decay*s->p[i];
                    break;
                default: return AX_INVALID;
                }
                double next = s->p[i]-lr*update;
                if (!isfinite(next) || !isfinite(m) || !isfinite(v)) return AX_NUMERIC;
                if (commit) {
                    s->p[i] = next;
                    first[i] = m;
                    second[i] = v;
                }
            }
        }
    }
    ++s->step;
    return AX_OK;
}
