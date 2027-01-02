/* ann: a tiny neural network library for Python. No dependencies. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>
#include <limits.h>

#include "axon_core.h"
#include "conv2d.h"
#include "pool2d.h"
typedef struct {
    PyObject_HEAD
    Axon core;
} ANN;

static int failed(int status) {
    if (status == AX_OK) return 0;
    if (status == AX_MEMORY) PyErr_NoMemory();
    else if (status == AX_NUMERIC) PyErr_SetString(PyExc_FloatingPointError, "nonfinite computation");
    else if (!PyErr_Occurred()) PyErr_SetString(PyExc_ValueError, "invalid network or targets");
    return 1;
}

static int progress(int epoch, double loss) {
    if (epoch) {
        char msg[96];
        PyOS_snprintf(msg, sizeof msg, "epoch %d  loss %.6f", epoch, loss);
        PySys_WriteStdout("%s\n", msg);
    }
    return PyErr_CheckSignals();
}
static const char *TASKS[] = {"binary", "multiclass", "regression"};
static const char *ACTS[] = {"tanh", "relu", "sigmoid"};

static PyTypeObject ANNType;

static int lookup(const char *v, const char **names) {
    for (int i = 0; i < 3; i++)
        if (!strcmp(v, names[i])) return i;
    return -1;
}

static PyObject *ann_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    static char *keys[] = {"layers", "activation", "task", "seed", "_config", NULL};
    PyObject *layers, *seq, *config = NULL;
    const char *act = "tanh", *task = "auto";
    unsigned long long seed = 42;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|ssKO", keys,
                                     &layers, &act, &task, &seed, &config))
        return NULL;
    int a = lookup(act, ACTS), t = lookup(task, TASKS);
    if (a < 0 || (t < 0 && strcmp(task, "auto"))) {
        PyErr_SetString(PyExc_ValueError, "unknown activation or task");
        return NULL;
    }
    seq = PySequence_Tuple(layers);
    if (!seq) return NULL;
    Py_ssize_t n = PySequence_Fast_GET_SIZE(seq);
    ANN *s = (ANN *)type->tp_alloc(type, 0);
    if (!s) { Py_DECREF(seq); return NULL; }
    if (n < 2 || n > MAXL) {
        PyErr_SetString(PyExc_ValueError, "need 2 to 16 layers");
        goto fail;
    }
    s->core.n = (int)n; s->core.act = a; s->core.task = t;
    for (int i = 0; i < n; i++) {
        long v = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
        if (PyErr_Occurred()) goto fail;
        if (v < 1 || v > MAXN) {
            PyErr_SetString(PyExc_ValueError, "layer size out of range");
            goto fail;
        }
        s->core.size[i] = (int)v;
    }
    if (failed(axon_init(&s->core, s->core.size, n, a, t, seed))) goto fail;
    if (config) {
        int he[MAXL] = {0};
        if (!PyTuple_Check(config) || PyTuple_GET_SIZE(config) != n-1) {
            PyErr_SetString(PyExc_ValueError, "expected one configuration per dense layer");
            goto fail;
        }
        for (int l=1; l<n; ++l) {
            int act_id;
            double rate;
            if (!PyArg_ParseTuple(PyTuple_GET_ITEM(config,l-1), "idi",
                                  &act_id, &rate, &he[l])) goto fail;
            if (act_id < TANH || act_id > SIGMOID || !(rate >= 0 && rate < 1) ||
                (l == n-1 && rate != 0)) {
                PyErr_SetString(PyExc_ValueError, "invalid layer configuration");
                goto fail;
            }
            s->core.activation[l] = act_id;
            s->core.dropout[l] = rate;
        }
        s->core.rng = seed * 2654435761ULL + 0x9E3779B97F4A7C15ULL;
        if (!s->core.rng) s->core.rng = 1;
        axon_initialize_weights(&s->core, he);
    }
    Py_DECREF(seq);
    return (PyObject *)s;
fail:
    Py_DECREF(seq);
    Py_DECREF(s);
    return NULL;
}

static void ann_dealloc(ANN *s) {
    axon_free(&s->core);
    Py_TYPE(s)->tp_free((PyObject *)s);
}

/* copy one row (a list, or a bare number when width is 1) into out */
static int read_row(PyObject *o, double *out, int width) {
    if (PyMemoryView_Check(o)) {
        Py_buffer buf;
        if (PyObject_GetBuffer(o, &buf, PyBUF_FORMAT | PyBUF_STRIDES)) return -1;
        if (buf.ndim == 1 && buf.format && !strcmp(buf.format, "d") &&
            buf.len == (Py_ssize_t)width * (Py_ssize_t)sizeof(double) &&
            PyBuffer_IsContiguous(&buf, 'C')) {
            memcpy(out, buf.buf, (size_t)buf.len);
            PyBuffer_Release(&buf);
            goto validate;
        }
        PyBuffer_Release(&buf);
    }
    if (width == 1 && PyNumber_Check(o) && !PySequence_Check(o)) {
        out[0] = PyFloat_AsDouble(o);
    } else {
        PyObject *r = PySequence_Fast(o, "each row must be a list of numbers");
        if (!r) return -1;
        if (PySequence_Fast_GET_SIZE(r) != width) {
            PyErr_Format(PyExc_ValueError, "each row needs %d values", width);
            Py_DECREF(r);
            return -1;
        }
        for (int i = 0; i < width && !PyErr_Occurred(); i++) {
            PyObject *v = PySequence_GetItem(r, i);
            if (!v) break;
            out[i] = PyFloat_AsDouble(v);
            Py_DECREF(v);
        }
        Py_DECREF(r);
    }
    if (PyErr_Occurred()) return -1;
validate:
    for (int i = 0; i < width; i++)
        if (!isfinite(out[i])) {
            PyErr_SetString(PyExc_ValueError, "data contains NaN or infinity");
            return -1;
        }
    return 0;
}

/* read a whole dataset into a flat array. labels=1: class indices allowed */
static double *read_data(PyObject *o, int width, Py_ssize_t *rows, int labels) {
    PyObject *seq = PySequence_Tuple(o);
    if (!seq) return NULL;
    Py_ssize_t n = PyTuple_GET_SIZE(seq);
    double *d = NULL;
    if (n == 0) {
        PyErr_SetString(PyExc_ValueError, "data is empty");
        goto fail;
    }
    d = PyMem_Calloc(n, width * sizeof(double));
    if (!d) { PyErr_NoMemory(); goto fail; }
    for (Py_ssize_t r = 0; r < n; r++) {
        PyObject *item = PyTuple_GET_ITEM(seq, r);
        if (labels && width > 1 && !PySequence_Check(item)) {
            double c = PyFloat_AsDouble(item);
            if (PyErr_Occurred()) goto fail;
            if (!(c >= 0 && c < width) || c != floor(c)) {
                PyErr_SetString(PyExc_ValueError, "bad class label");
                goto fail;
            }
            d[r * width + (int)c] = 1.0;
        } else if (read_row(item, d + r * width, width)) goto fail;
    }
    *rows = n;
    Py_DECREF(seq);
    return d;
fail:
    PyMem_Free(d);
    Py_DECREF(seq);
    return NULL;
}

static PyObject *train_impl(ANN *s, PyObject *args, PyObject *kw, int single) {
    static char *keys[] = {"X", "y", "epochs", "lr", "batch", "verbose",
                           "optimizer", "clip_norm", "decay", "weight_decay", "reset", NULL};
    static const char *names[] = {"adam","sgd","momentum","nesterov","adagrad","rmsprop","adamw"};
    PyObject *Xo, *yo, *result = NULL;
    int epochs = 1000, verbose = 0, reset = 0;
    double loss = 0;
    const char *name = NULL;
    AxOptions o = s->core.options;
    int previous_batch = o.batch;
    if (single) {
        static char *batch_keys[] = {"X", "y", "lr", "optimizer", "clip_norm",
                                     "decay", "weight_decay", "reset", NULL};
        epochs = 1;
        if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|$dsdddp:train_batch", batch_keys,
                &Xo,&yo,&o.lr,&name,&o.clip,&o.decay,&o.weight_decay,&reset))
            return NULL;
    } else if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|idip$sdddp", keys,
             &Xo,&yo,&epochs,&o.lr,&o.batch,&verbose,&name,&o.clip,&o.decay,&o.weight_decay,&reset))
        return NULL;
    if (name) {
        int kind = 0;
        while (kind <= AX_ADAMW && strcmp(name,names[kind])) ++kind;
        if (kind > AX_ADAMW) {
            PyErr_SetString(PyExc_ValueError, "unknown optimizer");
            return NULL;
        }
        if (kind != o.kind && !PyDict_GetItemString(kw,"weight_decay"))
            o.weight_decay = kind == AX_ADAMW ? .01 : 0;
        o.kind = kind;
    }
    if (epochs < 1) {
        PyErr_SetString(PyExc_ValueError, "epochs must be positive");
        return NULL;
    }
    int ni = s->core.size[0], no = s->core.size[s->core.n - 1];
    Py_ssize_t rows, yrows;
    double *X = NULL, *y = NULL;
    X = read_data(Xo, ni, &rows, 0);
    if (!X) goto done;
    y = read_data(yo, no, &yrows, s->core.task == AUTO || s->core.task == MULTI);
    if (!y) goto done;
    if (rows != yrows) {
        PyErr_SetString(PyExc_ValueError, "X and y have different lengths");
        goto done;
    }
    if (axon_all_frozen(&s->core)) {
        PyErr_SetString(PyExc_ValueError, "all dense layers are frozen");
        goto done;
    }
    if (single) {
        if (rows > INT_MAX) {
            PyErr_SetString(PyExc_OverflowError, "batch too large");
            goto done;
        }
        o.batch = (int)rows;
    }
    if (failed(axon_train_options(&s->core, X, y, rows, epochs, o, reset, verbose, progress, &loss)))
        goto done;
    if (!PyErr_Occurred())
        result = PyFloat_FromDouble(loss);
done:
    if (single) s->core.options.batch = previous_batch;
    PyMem_Free(X);
    PyMem_Free(y);
    return result;
}
static PyObject *ann_train(ANN *s, PyObject *args, PyObject *kw) {
    return train_impl(s, args, kw, 0);
}

static PyObject *ann_train_batch(ANN *s, PyObject *args, PyObject *kw) {
    return train_impl(s, args, kw, 1);
}

static PyObject *infer(ANN *s, PyObject *Xo, int layer) {
    int hidden = layer < s->core.n - 1;
    if (!hidden && s->core.task == AUTO) {
        PyErr_SetString(PyExc_RuntimeError, "train first or specify task");
        return NULL;
    }
    int ni = s->core.size[0], no = s->core.size[layer];
    Py_ssize_t rows, total = 0;
    for (int l = 0; l <= layer; l++) total += s->core.size[l];
    double *X = read_data(Xo, ni, &rows, 0);
    if (!X) return NULL;
    double *a = PyMem_Calloc(total, sizeof(double));
    PyObject *res = a ? PyList_New(rows) : PyErr_NoMemory();
    for (Py_ssize_t r = 0; res && r < rows; r++) {
        double *out = hidden ? axon_encode(&s->core, X + r * ni, a, layer)
                             : axon_forward(&s->core, X + r * ni, a);
        if (!out) { failed(AX_NUMERIC); Py_CLEAR(res); break; }
        PyObject *item;
        if (!hidden && no == 1) item = PyFloat_FromDouble(out[0]);
        else {
            item = PyList_New(no);
            for (int j = 0; item && j < no; j++) {
                PyObject *f = PyFloat_FromDouble(out[j]);
                if (!f) Py_CLEAR(item);
                else PyList_SET_ITEM(item, j, f);
            }
        }
        if (!item) Py_CLEAR(res);
        else PyList_SET_ITEM(res, r, item);
    }
    PyMem_Free(a); PyMem_Free(X);
    return res;
}

static PyObject *ann_predict(ANN *s, PyObject *Xo) {
    return infer(s, Xo, s->core.n - 1);
}

static PyObject *ann_encode(ANN *s, PyObject *args, PyObject *kw) {
    static char *keys[] = {"X", "layer", NULL};
    PyObject *Xo;
    int layer = -1;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|i:encode", keys, &Xo, &layer))
        return NULL;
    int count = s->core.n - 2;
    if (layer < 0) layer += count;
    if (layer < 0 || layer >= count) {
        PyErr_SetString(PyExc_ValueError, "select an existing hidden layer");
        return NULL;
    }
    return infer(s, Xo, layer + 1);
}

/* file: magic, {n, act, task}, sizes, weights (same-machine byte order) */
static PyObject *ann_save(ANN *s, PyObject *args) {
    PyObject *path;
    if (!PyArg_ParseTuple(args, "O&", PyUnicode_FSConverter, &path)) return NULL;
    FILE *f = fopen(PyBytes_AS_STRING(path), "wb");
    Py_DECREF(path);
    if (!f) return PyErr_SetFromErrno(PyExc_OSError);
    int head[3] = {s->core.n, s->core.act, s->core.task};
    AxOptions o = s->core.options;
    int settings[] = {o.kind, o.batch};
    double rates[] = {o.lr, o.clip, o.decay, o.weight_decay};
    uint64_t state[] = {s->core.rng, s->core.step};
    size_t len = 2*(size_t)s->core.np;
    int ok = fwrite(s->core.frozen ? "ANN4" : "ANN3", 1, 4, f) == 4 && fwrite(head, sizeof(int), 3, f) == 3
          && fwrite(s->core.size, sizeof(int), s->core.n, f) == (size_t)s->core.n
          && fwrite(s->core.activation, sizeof(int), head[0], f) == (size_t)head[0]
          && fwrite(s->core.dropout, sizeof(double), head[0], f) == (size_t)head[0]
          && fwrite(s->core.p, sizeof(double), s->core.np, f) == (size_t)s->core.np
          && fwrite(settings,sizeof settings,1,f) == 1
          && fwrite(rates,sizeof rates,1,f) == 1
          && fwrite(state,sizeof state,1,f) == 1
          && (!state[1] || fwrite(s->core.moments,sizeof(double),len,f) == len)
          && (!s->core.frozen || fwrite(&s->core.frozen,sizeof(uint32_t),1,f) == 1);
    if (fclose(f) || !ok) return PyErr_SetFromErrno(PyExc_OSError);
    Py_RETURN_NONE;
}

static PyObject *ann_load(PyObject *mod, PyObject *args) {
    PyObject *path;
    if (!PyArg_ParseTuple(args, "O&", PyUnicode_FSConverter, &path)) return NULL;
    FILE *f = fopen(PyBytes_AS_STRING(path), "rb");
    Py_DECREF(path);
    if (!f) return PyErr_SetFromErrno(PyExc_OSError);
    char magic[4];
    int head[3];
    ANN *s = (ANN *)ANNType.tp_alloc(&ANNType, 0);
    if (!s) { fclose(f); return NULL; }
    if (fread(magic, 1, 4, f) != 4 || (memcmp(magic, "ANN1", 4) && memcmp(magic, "ANN2", 4) && memcmp(magic, "ANN3", 4) && memcmp(magic, "ANN4", 4))
        || fread(head, sizeof(int), 3, f) != 3 || head[0] < 2 || head[0] > MAXL
        || head[1] < TANH || head[1] > SIGMOID
        || head[2] < AUTO || head[2] > REGRESSION) goto bad;
    s->core.n = head[0]; s->core.act = head[1]; s->core.task = head[2]; s->core.rng = 1;
    if (fread(s->core.size, sizeof(int), s->core.n, f) != (size_t)s->core.n) goto bad;
    for (int i = 0; i < s->core.n; i++)
        if (s->core.size[i] < 1 || s->core.size[i] > MAXN) goto bad;
    if ((s->core.task == MULTI && s->core.size[s->core.n - 1] < 2) ||
        (s->core.task == BINARY && s->core.size[s->core.n - 1] != 1)) {
        PyErr_SetString(PyExc_ValueError, "incompatible task and output width");
        goto fail;
    }
    if (failed(axon_init(&s->core, s->core.size, s->core.n, s->core.act, s->core.task, 1))) goto fail;
    if (memcmp(magic, "ANN1", 4)) {
        size_t n = head[0];
        if (fread(s->core.activation,sizeof(int),n,f) != n ||
            fread(s->core.dropout,sizeof(double),n,f) != n) goto bad;
        for (size_t l=0; l<n; ++l) {
            double rate = s->core.dropout[l];
            if (s->core.activation[l] < TANH || s->core.activation[l] > SIGMOID ||
                !(rate >= 0 && rate < 1) || (l == n-1 && rate != 0)) goto bad;
        }
    }
    if (fread(s->core.p, sizeof(double), s->core.np, f) != (size_t)s->core.np) goto bad;
    for (Py_ssize_t i=0; i<s->core.np; ++i) if (!isfinite(s->core.p[i])) goto bad;
    if (!memcmp(magic,"ANN3",4) || !memcmp(magic,"ANN4",4)) {
        int settings[2];
        double rates[4];
        uint64_t state[2];
        if (fread(settings,sizeof settings,1,f)!=1 || fread(rates,sizeof rates,1,f)!=1 ||
            fread(state,sizeof state,1,f)!=1 || !state[0] || state[1]==UINT64_MAX) goto bad;
        AxOptions o = {settings[0],settings[1],rates[0],rates[1],rates[2],rates[3]};
        if (failed(axon_prepare(&s->core,o,1))) goto fail;
        s->core.rng = state[0];
        s->core.step = state[1];
        if (state[1]) {
            size_t len = 2*(size_t)s->core.np;
            double *m = s->core.moments;
            if (fread(m,sizeof(double),len,f)!=len) goto bad;
            for (size_t i=0; i<len; ++i)
                if (!isfinite(m[i]) || (i>=len/2 && m[i]<0)) goto bad;
        }
    }
    if (!memcmp(magic, "ANN4", 4)) {
        if (fread(&s->core.frozen, sizeof(uint32_t), 1, f) != 1 ||
            (s->core.frozen >> (s->core.n - 1))) goto bad;
    }
    if (fgetc(f) != EOF || ferror(f)) goto bad;
    fclose(f);
    return (PyObject *)s;
bad:
    PyErr_SetString(PyExc_ValueError, "not a valid ann model file");
fail:
    fclose(f);
    Py_DECREF(s);
    return NULL;
}

/* Expose topology for checking estimator metadata without running inference. */
static PyObject *ann_estimator_activation(ANN *s, PyObject *unused) {
    (void)unused;
    for (int l = 1; l < s->core.n - 1; ++l) {
        if (s->core.activation[l] != s->core.act || s->core.dropout[l] != 0)
            Py_RETURN_NONE;
    }
    return PyUnicode_FromString(ACTS[s->core.act]);
}

static PyObject *ann_layout(ANN *s, PyObject *unused) {
    PyObject *sizes = PyTuple_New(s->core.n);
    if (!sizes) return NULL;
    for (int i=0; i<s->core.n; ++i) {
        PyObject *width = PyLong_FromLong(s->core.size[i]);
        if (!width) { Py_DECREF(sizes); return NULL; }
        PyTuple_SET_ITEM(sizes,i,width);
    }
    const char *task = s->core.task == AUTO ? "auto" : TASKS[s->core.task];
    return Py_BuildValue("Ns",sizes,task);
}

static PyObject *copy_vector(const double *values, Py_ssize_t count) {
    PyObject *result = PyList_New(count);
    if (!result) return NULL;
    for (Py_ssize_t i = 0; i < count; ++i) {
        PyObject *value = PyFloat_FromDouble(values[i]);
        if (!value) { Py_DECREF(result); return NULL; }
        PyList_SET_ITEM(result, i, value);
    }
    return result;
}

static PyObject *ann_parameter_count(ANN *s, PyObject *unused) {
    (void)unused;
    return PyLong_FromSsize_t(s->core.np);
}

static PyObject *ann_parameters(ANN *s, PyObject *unused) {
    (void)unused;
    return copy_vector(s->core.p, s->core.np);
}

static PyObject *ann_gradients(ANN *s, PyObject *args, PyObject *kw) {
    static char *keys[] = {"X", "y", NULL};
    PyObject *xo, *yo, *result = NULL;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO:gradients", keys, &xo, &yo))
        return NULL;
    Axon *net = &s->core;
    Py_ssize_t rows, targets;
    double *x = read_data(xo, net->size[0], &rows, 0);
    if (!x) return NULL;
    double *y = read_data(yo, net->size[net->n-1], &targets,
                          net->task == AUTO || net->task == MULTI);
    double *g = NULL;
    if (!y) goto done;
    if (rows != targets) {
        PyErr_SetString(PyExc_ValueError, "X and y have different lengths");
        goto done;
    }
    g = PyMem_Calloc(net->np, sizeof(double));
    if (!g) { PyErr_NoMemory(); goto done; }
    if (!failed(axon_gradients(net, x, y, rows, g)))
        result = copy_vector(g, net->np);
done:
    PyMem_Free(x);
    PyMem_Free(y);
    PyMem_Free(g);
    return result;
}

/* Local replay identity excludes the trainable output and optimizer. */
static PyObject *ann_encoder_state(ANN *s, PyObject *unused) {
    (void)unused;
    Axon *net = &s->core;
    int hidden = net->n - 2;
    if (hidden < 1 || (net->frozen & ((1u << hidden)-1)) != ((1u << hidden)-1)) {
        PyErr_SetString(PyExc_ValueError, "replay requires a frozen hidden encoder");
        return NULL;
    }
    return Py_BuildValue("(NN)",
        PyBytes_FromStringAndSize((const char *)(net->activation+1), hidden*sizeof(int)),
        PyBytes_FromStringAndSize((const char *)net->p, net->off[net->n-1]*sizeof(double)));
}

static PyObject *ann_clear_workspace(ANN *s, PyObject *unused) {
    (void)unused;
    if (s->core.work.busy) {
        PyErr_SetString(PyExc_RuntimeError, "training in progress");
        return NULL;
    }
    axon_clear_workspace(&s->core);
    Py_RETURN_NONE;
}

static PyObject *set_frozen(ANN *s, PyObject *arg, int freeze) {
    if (!PyLong_Check(arg) || PyBool_Check(arg)) {
        PyErr_SetString(PyExc_TypeError, "expected a dense layer index");
        return NULL;
    }
    Py_ssize_t layer = PyLong_AsSsize_t(arg);
    if (PyErr_Occurred()) return NULL;
    int count = s->core.n - 1;
    if (layer < 0) layer += count;
    if (layer < 0 || layer >= count) {
        PyErr_SetString(PyExc_ValueError, "select an existing dense layer");
        return NULL;
    }
    uint32_t bit = 1u << layer;
    if (freeze) s->core.frozen |= bit;
    else s->core.frozen &= ~bit;
    Py_RETURN_NONE;
}

static PyObject *ann_freeze(ANN *s, PyObject *layer) {
    return set_frozen(s, layer, 1);
}

static PyObject *ann_unfreeze(ANN *s, PyObject *layer) {
    return set_frozen(s, layer, 0);
}

static PyObject *ann_frozen_layers(ANN *s, PyObject *unused) {
    (void)unused;
    PyObject *layers = PyList_New(0);
    if (!layers) return NULL;
    for (int l = 1; l < s->core.n; ++l) {
        if (!axon_frozen(&s->core, l)) continue;
        PyObject *id = PyLong_FromLong(l - 1);
        if (!id || PyList_Append(layers, id) < 0) {
            Py_XDECREF(id);
            Py_DECREF(layers);
            return NULL;
        }
        Py_DECREF(id);
    }
    return layers;
}

static PyObject *ann_trainable_count(ANN *s, PyObject *unused) {
    (void)unused;
    ptrdiff_t count = 0;
    for (int l = 1; l < s->core.n; ++l)
        if (!axon_frozen(&s->core, l))
            count += axon_layer_end(&s->core, l) - s->core.off[l];
    return PyLong_FromSsize_t(count);
}

/* Return loss, dense gradients and the upstream signal without updating. */
static PyObject *cnn_grad(ANN *self, PyObject *args) {
    PyObject *features, *labels, *result = NULL;
    if (!PyArg_ParseTuple(args, "OO", &features, &labels)) return NULL;
    Axon *s = &self->core;
    Py_ssize_t rows, n;
    double *x = read_data(features,s->size[0],&rows,0);
    if (!x) return NULL;
    double *y = read_data(labels,s->size[s->n-1],&n,s->task==MULTI);
    double *dx = NULL, *g = NULL, loss = 0;
    if (!y) goto done;
    if (rows != n || rows > PY_SSIZE_T_MAX/s->size[0]) {
        failed(AX_INVALID);
        goto done;
    }
    Py_ssize_t count = rows*s->size[0];
    dx = PyMem_Calloc(count,sizeof(double));
    g = PyMem_Calloc(s->np,sizeof(double));
    if (!dx || !g) { PyErr_NoMemory(); goto done; }
    if (failed(axon_loss_gradients(s,x,y,rows,g,dx,&loss))) goto done;
    PyObject *params = copy_vector(g,s->np);
    if (!params) goto done;
    PyObject *signal = copy_vector(dx,count);
    if (!signal) { Py_DECREF(params); goto done; }
    result = Py_BuildValue("dNN",loss,params,signal);
done:
    PyMem_Free(x); PyMem_Free(y); PyMem_Free(dx); PyMem_Free(g);
    return result;
}

static PyObject *cnn_sgd(ANN *self, PyObject *args) {
    PyObject *gradient;
    double lr;
    if (!PyArg_ParseTuple(args,"Od",&gradient,&lr)) return NULL;
    Axon *s = &self->core;
    if (!isfinite(lr) || lr<=0 || s->work.busy || s->frozen || s->step) {
        failed(AX_INVALID);
        return NULL;
    }
    double *next = PyMem_Calloc(s->np,sizeof(double));
    if (!next) return PyErr_NoMemory();
    if (read_row(gradient,next,(int)s->np)) { PyMem_Free(next); return NULL; }
    for (ptrdiff_t i=0; i<s->np; ++i) {
        next[i] = s->p[i] - lr*next[i];
        if (!isfinite(next[i])) {
            PyMem_Free(next);
            failed(AX_NUMERIC);
            return NULL;
        }
    }
    memcpy(s->p,next,s->np*sizeof(double));
    PyMem_Free(next);
    Py_RETURN_NONE;
}

/* Stage one contiguous parameter block with the native adaptive optimizer.
   None selects the dense head, committed last after all spatial blocks. */
static PyObject *cnn_adam(ANN *self, PyObject *args) {
    PyObject *params, *grad, *state, *result = NULL;
    long long step;
    double lr, decay;
    if (!PyArg_ParseTuple(args,"OOOLdd",&params,&grad,&state,&step,&lr,&decay))
        return NULL;
    Axon *head = &self->core;
    Py_ssize_t n = params == Py_None ? head->np : PySequence_Size(params);
    if (n < 0) return NULL;
    if (!n || n > MAXP || step < 0 || !isfinite(lr) || lr <= 0 ||
        !isfinite(decay) || decay < 0 || head->work.busy || head->frozen || head->step ||
        (step == 0 ? state != Py_None :
         (!PyBytes_Check(state) || PyBytes_GET_SIZE(state) != (Py_ssize_t)(2*n*sizeof(double))))) {
        failed(AX_INVALID);
        return NULL;
    }
    Axon block = {0};
    block.n = 2;
    block.np = n;
    block.step = (uint64_t)step;
    block.options = (AxOptions){decay ? AX_ADAMW : AX_ADAM, 1, lr, 0, 0, decay};
    block.p = PyMem_Calloc(n,sizeof(double));
    block.moments = PyMem_Calloc(2*n,sizeof(double));
    double *g = PyMem_Calloc(n,sizeof(double));
    if (!block.p || !block.moments || !g) { PyErr_NoMemory(); goto done; }
    if (step) memcpy(block.moments,PyBytes_AS_STRING(state),2*n*sizeof(double));
    if (params == Py_None) memcpy(block.p,head->p,n*sizeof(double));
    else if (read_row(params,block.p,(int)n)) goto done;
    if (read_row(grad,g,(int)n) || failed(axon_update(&block,g,1))) goto done;
    PyObject *next = PyBytes_FromStringAndSize((char *)block.moments,2*n*sizeof(double));
    if (!next) goto done;
    if (params == Py_None) {
        memcpy(head->p,block.p,n*sizeof(double));
        result = next;
    } else {
        PyObject *values = copy_vector(block.p,n);
        if (values) result = Py_BuildValue("NN",values,next);
        else Py_DECREF(next);
    }
done:
    PyMem_Free(block.p);
    PyMem_Free(block.moments);
    PyMem_Free(g);
    return result;
}

static PyMethodDef methods[] = {
    {"_cnn_adam", (PyCFunction)cnn_adam, METH_VARARGS, NULL},
    {"_cnn_grad", (PyCFunction)cnn_grad, METH_VARARGS, NULL},
    {"_cnn_sgd", (PyCFunction)cnn_sgd, METH_VARARGS, NULL},
    {"freeze", (PyCFunction)ann_freeze, METH_O, "Freeze a dense layer by index, including biases."},
    {"unfreeze", (PyCFunction)ann_unfreeze, METH_O, "Enable updates for a dense layer."},
    {"clear_workspace", (PyCFunction)ann_clear_workspace, METH_NOARGS, "Release cached training buffers."},
    {"frozen_layers", (PyCFunction)ann_frozen_layers, METH_NOARGS, "List frozen dense indices."},
    {"trainable_parameter_count", (PyCFunction)ann_trainable_count, METH_NOARGS,
     "Count unfrozen weights and biases."},
    {"parameter_count", (PyCFunction)ann_parameter_count, METH_NOARGS,
     "Return the number of weights and biases."},
    {"parameters", (PyCFunction)ann_parameters, METH_NOARGS,
     "Return a flat copy of weights and biases in native order."},
    {"gradients", (PyCFunction)(void (*)(void))ann_gradients, METH_VARARGS | METH_KEYWORDS,
     "gradients(X, y) -> mean loss gradients in parameters() order, dropout disabled."},
    {"_encoder_state", (PyCFunction)ann_encoder_state, METH_NOARGS, NULL},
    {"_estimator_activation", (PyCFunction)ann_estimator_activation, METH_NOARGS, NULL},
    {"_layout", (PyCFunction)ann_layout, METH_NOARGS, NULL},
    {"train", (PyCFunction)(void (*)(void))ann_train, METH_VARARGS | METH_KEYWORDS,
     "train(X, y, epochs=1000, lr=0.01, batch=32, verbose=False, *, optimizer, clip_norm, decay, weight_decay, reset) -> final loss"},
    {"train_batch", (PyCFunction)(void (*)(void))ann_train_batch, METH_VARARGS | METH_KEYWORDS,
     "train_batch(X, y, **options) -> mean loss before one optimizer step"},
    {"encode", (PyCFunction)(void (*)(void))ann_encode, METH_VARARGS | METH_KEYWORDS,
     "encode(X, layer=-1) -> hidden activations with dropout disabled"},
    {"predict", (PyCFunction)ann_predict, METH_O, "predict(X) -> list"},
    {"save", (PyCFunction)ann_save, METH_VARARGS, "save(path)"},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject ANNType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "ann.ANN",
    .tp_basicsize = sizeof(ANN),
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "ANN(layers, activation='tanh', task='auto', seed=42)",
    .tp_new = ann_new,
    .tp_dealloc = (destructor)ann_dealloc,
    .tp_methods = methods,
};

static int spatial_size_ok(const size_t shape[4]) {
    size_t count = 1;
    for (int i=0; i<4; ++i) {
        if (!shape[i] || shape[i] > MAXP/count) return 0;
        count *= shape[i];
    }
    return 1;
}

/* Private NCHW inference adapter. Shapes and flat lengths are checked here
   even when called independently of the Python model builder. */
static PyObject *spatial(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *upstream = NULL, *values, *weights, *bias, *result = NULL;
    int n,c,h,width,o,kh,kw,sh,sw,ph,pw,mode;
    if (!PyArg_ParseTuple(args, "O(iiii)(iiiiiiii)OO|O", &values,&n,&c,&h,&width,
                          &o,&kh,&kw,&sh,&sw,&ph,&pw,&mode,&weights,&bias,&upstream))
        return NULL;
    /* Modes: linear convolution, ReLU convolution, max pool, mean pool. */
    if (n<=0 || c<=0 || h<=0 || width<=0 || o<=0 || kh<=0 || kw<=0 ||
        sh<=0 || sw<=0 || ph<0 || pw<0 || mode<0 || mode>3 ||
        (mode>=2 && (o!=c || ph || pw))) {
        PyErr_SetString(PyExc_ValueError, "invalid spatial configuration");
        return NULL;
    }
    size_t xs[] = {n,c,h,width}, ws[] = {o,c,kh,kw}, ys[4];
    AxConv2D conv = {sh,sw,ph,pw};
    AxPool2D pool = {kh,kw,sh,sw, mode==2 ? AX_POOL_MAX : AX_POOL_AVG};
    AxTensor x = {0}, w = {0}, b = {0}, y = {0};
    AxTensor dx={0}, dw={0}, db={0}, mask={0};
    if (!spatial_size_ok(xs)) goto invalid;
    x = ax_tensor_alloc(4,xs);
    if (!x.data) goto memory;
    if (read_row(values,x.data,(int)x.count)) goto done;
    if (mode < 2) {
        if (!spatial_size_ok(ws)) goto invalid;
        w = ax_tensor_alloc(4,ws);
        b = ax_tensor_alloc(1,ws);
        if (!w.data || !b.data) goto memory;
        if (read_row(weights,w.data,(int)w.count) || read_row(bias,b.data,o)) goto done;
        if (ax_conv2d_shape(x,w,conv,ys)) goto invalid;
    } else if (ax_pool2d_shape(x,pool,ys)) goto invalid;
    if (!spatial_size_ok(ys)) goto invalid;
    y = ax_tensor_alloc(4,ys);
    if (!y.data) goto memory;
    if (upstream) {
        dx = ax_tensor_alloc(4,xs);
        if (!dx.data) goto memory;
        if (read_row(upstream,y.data,(int)y.count)) goto done;
        if (mode < 2) {
            dw = ax_tensor_alloc(4,ws);
            db = ax_tensor_alloc(1,ws);
            if (!dw.data || !db.data) goto memory;
            if (mode==1) {
                mask = ax_tensor_alloc(4,ys);
                if (!mask.data) goto memory;
                if (ax_conv2d_forward(mask,x,w,&b,conv)) goto invalid;
                for (size_t i=0; i<y.count; ++i)
                    if (mask.data[i]<=0) y.data[i]=0;
            }
            if (ax_conv2d_backward(dx,dw,&db,x,w,y,conv)) goto invalid;
        } else if (ax_pool2d_backward(dx,x,y,pool)) goto invalid;
        AxTensor grads[] = {dx,dw,db};
        result = PyTuple_New(3);
        if (!result) goto done;
        for (int k=0; k<3; ++k) {
            for (size_t j=0; j<grads[k].count; ++j)
                if (!isfinite(grads[k].data[j])) {
                    Py_CLEAR(result); failed(AX_NUMERIC); goto done;
                }
            PyObject *part = copy_vector(grads[k].data,(Py_ssize_t)grads[k].count);
            if (!part) { Py_CLEAR(result); goto done; }
            PyTuple_SET_ITEM(result,k,part);
        }
        goto done;
    }
    if (mode<2 ? ax_conv2d_forward(y,x,w,&b,conv) : ax_pool2d_forward(y,x,pool))
        goto invalid;
    for (size_t i=0; i<y.count; ++i) {
        if (!isfinite(y.data[i])) { failed(AX_NUMERIC); goto done; }
        if (mode==1 && y.data[i]<0) y.data[i]=0;
    }
    result = PyBytes_FromStringAndSize((const char *)y.data, (Py_ssize_t)(y.count*sizeof(double)));
    goto done;
invalid:
    PyErr_SetString(PyExc_ValueError,"invalid or oversized spatial tensor");
    goto done;
memory:
    PyErr_NoMemory();
done:
    free(dx.data); free(dw.data); free(db.data); free(mask.data);
    free(x.data); free(w.data); free(b.data); free(y.data);
    return result;
}

/* NCHW normalization. Backward recomputes batch statistics from the tape.
   All buffers are private, including proposed running statistics. */
static PyObject *batchnorm(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *input, *scale, *shift, *mean, *var, *grad = NULL, *result = NULL;
    int n, c, h, w, training;
    double eps, momentum;
    if (!PyArg_ParseTuple(args,"O(iiii)OOddOOp|O",&input,&n,&c,&h,&w,
                          &scale,&shift,&eps,&momentum,&mean,&var,&training,&grad))
        return NULL;
    size_t shape[] = {n,c,h,w};
    if (!spatial_size_ok(shape) || !(eps>0 && isfinite(eps)) ||
        !(momentum>=0 && momentum<=1) || (grad && !training)) {
        failed(AX_INVALID);
        return NULL;
    }
    size_t plane = (size_t)h*w, m = n*plane, total = m*c;
    if (training && m<2) {
        PyErr_SetString(PyExc_ValueError,"BatchNorm2D needs at least two values per channel");
        return NULL;
    }
    double *x = PyMem_Calloc(total,sizeof(double));
    double *y = PyMem_Calloc(total,sizeof(double));
    double *buf = PyMem_Calloc(6*(size_t)c,sizeof(double));
    if (!x || !y || !buf) { PyErr_NoMemory(); goto done; }
    double *gamma=buf, *beta=gamma+c, *mu=beta+c, *v=mu+c, *dg=v+c, *db=dg+c;
    if (read_row(input,x,(int)total) || read_row(scale,gamma,c) ||
        read_row(shift,beta,c) || read_row(mean,mu,c) || read_row(var,v,c) ||
        (grad && read_row(grad,y,(int)total))) goto done;

    for (int k=0; k<c; ++k) {
        if (v[k]<0) { failed(AX_INVALID); goto done; }
        double center=mu[k], variance=v[k];
        if (training) {
            double ss=0;
            size_t count=0;
            center=0;
            for (size_t base=k*plane; base<total; base+=c*plane)
            for (size_t j=base; j<base+plane; ++j) {
                double diff=x[j]-center;
                center += diff/(++count);
                ss += diff*(x[j]-center);
            }
            variance=ss/m;
            mu[k]=(1-momentum)*mu[k]+momentum*center;
            v[k]=(1-momentum)*v[k]+momentum*(ss/(m-1));
        }
        if (!isfinite(mu[k]) || !isfinite(v[k]) || !isfinite(variance+eps))
            goto numeric;
        double inv=1/sqrt(variance+eps);
        for (size_t base=k*plane; base<total; base+=c*plane)
        for (size_t j=base; j<base+plane; ++j) {
            x[j]=(x[j]-center)*inv;
            if (grad) {
                dg[k]+=y[j]*x[j];
                db[k]+=y[j];
            } else y[j]=gamma[k]*x[j]+beta[k];
        }
        if (grad) {
            if (!isfinite(dg[k]) || !isfinite(db[k])) goto numeric;
            for (size_t base=k*plane; base<total; base+=c*plane)
            for (size_t j=base; j<base+plane; ++j)
                y[j]=gamma[k]*inv*(y[j]-db[k]/m-x[j]*(dg[k]/m));
        }
    }
    for (size_t j=0; j<total; ++j)
        if (!isfinite(y[j])) goto numeric;
    PyObject *out=PyBytes_FromStringAndSize((char *)y,(Py_ssize_t)(total*sizeof(double)));
    if (!out) goto done;
    PyObject *a=copy_vector(grad ? dg : mu,c);
    if (!a) { Py_DECREF(out); goto done; }
    PyObject *b=copy_vector(grad ? db : v,c);
    if (!b) { Py_DECREF(a); Py_DECREF(out); goto done; }
    result=Py_BuildValue("NNN",out,a,b);
    goto done;
numeric:
    failed(AX_NUMERIC);
done:
    PyMem_Free(x); PyMem_Free(y); PyMem_Free(buf);
    return result;
}

/* A single keep bit per N,C plane, shared by forward and backward. */
static PyObject *dropout2d(PyObject *module, PyObject *args) {
    (void)module;
    PyObject *input, *mask;
    int n,c,h,w;
    double rate;
    if (!PyArg_ParseTuple(args,"O(iiii)O!d",&input,&n,&c,&h,&w,&PyBytes_Type,&mask,&rate))
        return NULL;
    size_t shape[] = {n,c,h,w};
    if (!spatial_size_ok(shape) || !(rate >= 0 && rate < 1) ||
        PyBytes_GET_SIZE(mask) != (Py_ssize_t)n*c) {
        failed(AX_INVALID);
        return NULL;
    }
    size_t plane = (size_t)h*w, count = (size_t)n*c*plane;
    double *values = PyMem_Calloc(count, sizeof(double));
    if (!values) return PyErr_NoMemory();
    PyObject *result = NULL;
    if (read_row(input,values,(int)count)) goto done;
    const unsigned char *keep = (const unsigned char *)PyBytes_AS_STRING(mask);
    double scale = 1.0/(1.0-rate);
    for (size_t i=0; i<(size_t)n*c; ++i) {
        if (keep[i]>1) { failed(AX_INVALID); goto done; }
        double *row = values+i*plane;
        for (size_t j=0; j<plane; ++j) {
            row[j] = keep[i] ? row[j]*scale : 0;
            if (!isfinite(row[j])) { failed(AX_NUMERIC); goto done; }
        }
    }
    result = PyBytes_FromStringAndSize((const char *)values,(Py_ssize_t)(count*sizeof(double)));
done:
    PyMem_Free(values);
    return result;
}

static PyMethodDef funcs[] = {
    {"_dropout2d", dropout2d, METH_VARARGS, NULL},
    {"_batchnorm", batchnorm, METH_VARARGS, NULL},
    {"_spatial", spatial, METH_VARARGS, NULL},
    {"load", ann_load, METH_VARARGS, "load(path) -> ANN"},
    {NULL, NULL, 0, NULL}
};

static struct PyModuleDef module = {
    PyModuleDef_HEAD_INIT, "ann", "Tiny neural networks in C.", -1, funcs
};

PyMODINIT_FUNC PyInit_ann(void) {
    if (PyType_Ready(&ANNType) < 0) return NULL;
    PyObject *m = PyModule_Create(&module);
    if (!m) return NULL;
    Py_INCREF(&ANNType);
    if (PyModule_AddObject(m, "ANN", (PyObject *)&ANNType) < 0) {
        Py_DECREF(&ANNType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
