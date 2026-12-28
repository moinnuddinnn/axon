/* ann: a tiny neural network library for Python. No dependencies. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <math.h>
#include <stdint.h>

#define MAXL 16
#define MAXN 100000
#define MAXP 50000000
enum { AUTO = -1, BINARY, MULTI, REGRESSION };
enum { TANH, RELU, SIGMOID };
static const char *TASKS[] = {"binary", "multiclass", "regression"};
static const char *ACTS[] = {"tanh", "relu", "sigmoid"};

typedef struct {
    PyObject_HEAD
    int n, act, task;              /* n = number of layers incl. input */
    int size[MAXL];
    Py_ssize_t off[MAXL], np;      /* parameter offsets and count */
    double *p;                     /* all weights and biases */
    uint64_t rng;
} ANN;

static PyTypeObject ANNType;

static double rnd(ANN *s) {        /* xorshift, uniform in [0,1) */
    uint64_t x = s->rng;
    x ^= x << 13; x ^= x >> 7; x ^= x << 17;
    s->rng = x;
    return (double)(x >> 11) / 9007199254740992.0;
}

static int lookup(const char *v, const char **names) {
    for (int i = 0; i < 3; i++)
        if (!strcmp(v, names[i])) return i;
    return -1;
}

/* allocate a network from s->n and s->size */
static int build(ANN *s) {
    s->np = 0;
    for (int l = 1; l < s->n; l++) {
        s->off[l] = s->np;
        long long add = (long long)s->size[l] * (s->size[l - 1] + 1);
        if (add > MAXP - s->np) {
            PyErr_SetString(PyExc_ValueError, "network is too large");
            return -1;
        }
        s->np += (Py_ssize_t)add;
    }
    s->p = PyMem_Calloc(s->np, sizeof(double));
    if (!s->p) { PyErr_NoMemory(); return -1; }
    return 0;
}

static PyObject *ann_new(PyTypeObject *type, PyObject *args, PyObject *kw) {
    static char *keys[] = {"layers", "activation", "task", "seed", NULL};
    PyObject *layers, *seq;
    const char *act = "tanh", *task = "auto";
    unsigned long long seed = 42;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "O|ssK", keys,
                                     &layers, &act, &task, &seed))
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
    s->n = (int)n; s->act = a; s->task = t;
    s->rng = seed * 2654435761ULL + 0x9E3779B97F4A7C15ULL;
    if (!s->rng) s->rng = 1;
    for (int i = 0; i < n; i++) {
        long v = PyLong_AsLong(PySequence_Fast_GET_ITEM(seq, i));
        if (PyErr_Occurred()) goto fail;
        if (v < 1 || v > MAXN) {
            PyErr_SetString(PyExc_ValueError, "layer size out of range");
            goto fail;
        }
        s->size[i] = (int)v;
    }
    if ((s->task == MULTI && s->size[s->n - 1] < 2) ||
        (s->task == BINARY && s->size[s->n - 1] != 1)) {
        PyErr_SetString(PyExc_ValueError, "incompatible task and output width");
        goto fail;
    }
    if (build(s)) goto fail;
    for (int l = 1; l < s->n; l++) {
        int in = s->size[l - 1], out = s->size[l];
        double lim = sqrt(6.0 / (a == RELU ? in : in + out));
        double *w = s->p + s->off[l];
        for (Py_ssize_t k = 0; k < (Py_ssize_t)in * out; k++)
            w[k] = (2 * rnd(s) - 1) * lim;
    }
    Py_DECREF(seq);
    return (PyObject *)s;
fail:
    Py_DECREF(seq);
    Py_DECREF(s);
    return NULL;
}

static void ann_dealloc(ANN *s) {
    PyMem_Free(s->p);
    Py_TYPE(s)->tp_free((PyObject *)s);
}

/* copy one row (a list, or a bare number when width is 1) into out */
static int read_row(PyObject *o, double *out, int width) {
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

/* activations of all layers live back to back in a */
static double *forward(ANN *s, const double *x, double *a) {
    memcpy(a, x, s->size[0] * sizeof(double));
    double *in = a;
    for (int l = 1; l < s->n; l++) {
        int ni = s->size[l - 1], no = s->size[l];
        double *out = in + ni;
        const double *w = s->p + s->off[l], *b = w + (Py_ssize_t)ni * no;
        for (int j = 0; j < no; j++) {
            double z = b[j];
            for (int i = 0; i < ni; i++) z += w[(Py_ssize_t)j * ni + i] * in[i];
            if (l < s->n - 1)
                z = s->act == TANH ? tanh(z)
                  : s->act == RELU ? (z > 0 ? z : 0)
                  : 1 / (1 + exp(-z));
            else if (s->task == BINARY)
                z = 1 / (1 + exp(-z));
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

static void backward(ANN *s, const double *a, const double *y,
                     double *d, double *g, Py_ssize_t total) {
    Py_ssize_t end = total - s->size[s->n - 1];
    for (int j = 0; j < s->size[s->n - 1]; j++) {
        double error = a[end + j] - y[j];
        d[end + j] = s->task == REGRESSION ? 2.0 * error / s->size[s->n - 1] : error;
    }
    for (int l = s->n - 1; l > 0; l--) {
        int ni = s->size[l - 1], no = s->size[l];
        Py_ssize_t prev = end - ni;
        const double *w = s->p + s->off[l];
        double *gw = g + s->off[l], *gb = gw + (Py_ssize_t)ni * no;
        for (int j = 0; j < no; j++) {
            double dj = d[end + j];
            gb[j] += dj;
            for (int i = 0; i < ni; i++) gw[(Py_ssize_t)j * ni + i] += dj * a[prev + i];
        }
        if (l > 1)
            for (int i = 0; i < ni; i++) {
                double sum = 0, v = a[prev + i];
                for (int j = 0; j < no; j++) sum += w[(Py_ssize_t)j * ni + i] * d[end + j];
                d[prev + i] = sum * (s->act == TANH ? 1 - v * v
                                   : s->act == RELU ? (v > 0)
                                   : v * (1 - v));
            }
        end = prev;
    }
}

static int detect_task(const double *y, Py_ssize_t rows, int width) {
    for (Py_ssize_t r = 0; r < rows; r++) {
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

static PyObject *ann_train(ANN *s, PyObject *args, PyObject *kw) {
    static char *keys[] = {"X", "y", "epochs", "lr", "batch", "verbose", NULL};
    PyObject *Xo, *yo, *result = NULL;
    int epochs = 1000, batch = 32, verbose = 0;
    double lr = 0.01, loss = 0;
    if (!PyArg_ParseTupleAndKeywords(args, kw, "OO|idip", keys,
                                     &Xo, &yo, &epochs, &lr, &batch, &verbose))
        return NULL;
    if (epochs < 1 || batch < 1 || !isfinite(lr) || lr <= 0) {
        PyErr_SetString(PyExc_ValueError, "epochs, batch and lr must be positive");
        return NULL;
    }
    int ni = s->size[0], no = s->size[s->n - 1];
    Py_ssize_t rows = 0, yrows = 0, total = 0, t = 0, *order = NULL;
    double *X = NULL, *y = NULL, *a = NULL, *d = NULL, *g = NULL, *m = NULL, *v = NULL;
    for (int l = 0; l < s->n; l++) total += s->size[l];

    X = read_data(Xo, ni, &rows, 0);
    if (!X) goto done;
    y = read_data(yo, no, &yrows, s->task == AUTO || s->task == MULTI);
    if (!y) goto done;
    if (rows != yrows) {
        PyErr_SetString(PyExc_ValueError, "X and y have different lengths");
        goto done;
    }
    int task = s->task == AUTO ? detect_task(y, rows, no) : s->task;
    if (task != REGRESSION) {
        for (Py_ssize_t r = 0; r < rows; ++r) {
            double sum = 0;
            for (int j = 0; j < no; ++j) {
                double label = y[r * no + j];
                if (label < 0 || label > 1) {
                    PyErr_SetString(PyExc_ValueError, "target must be in [0, 1]");
                    goto done;
                }
                sum += label;
            }
            if (task == MULTI && fabs(sum - 1.0) > 1e-7) {
                PyErr_SetString(PyExc_ValueError, "class probabilities must sum to one");
                goto done;
            }
        }
    }
    s->task = task;

    a = PyMem_Calloc(total, sizeof(double));
    d = PyMem_Calloc(total, sizeof(double));
    g = PyMem_Calloc(s->np, sizeof(double));
    m = PyMem_Calloc(s->np, sizeof(double));
    v = PyMem_Calloc(s->np, sizeof(double));
    order = PyMem_Calloc(rows, sizeof(Py_ssize_t));
    if (!a || !d || !g || !m || !v || !order) { PyErr_NoMemory(); goto done; }
    for (Py_ssize_t i = 0; i < rows; i++) order[i] = i;

    double b1 = 1, b2 = 1;
    for (int e = 0; e < epochs; e++) {
        for (Py_ssize_t i = rows - 1; i > 0; i--) {   /* shuffle */
            Py_ssize_t j = (Py_ssize_t)(rnd(s) * (i + 1)), tmp = order[i];
            order[i] = order[j]; order[j] = tmp;
        }
        loss = 0;
        for (Py_ssize_t start = 0; start < rows; start += batch) {
            Py_ssize_t count = rows - start < batch ? rows - start : batch;
            memset(g, 0, s->np * sizeof(double));
            for (Py_ssize_t k = 0; k < count; k++) {
                Py_ssize_t r = order[start + k];
                const double *target = y + r * no;
                double *out = forward(s, X + r * ni, a);
                for (int j = 0; j < no; j++) {
                    double o = fmin(fmax(out[j], 1e-12), 1 - 1e-12);
                    if (s->task == BINARY)
                        loss -= target[j] * log(o) + (1 - target[j]) * log(1 - o);
                    else if (s->task == MULTI)
                        loss -= target[j] * log(o);
                    else
                        loss += (out[j] - target[j]) * (out[j] - target[j]) / no;
                }
                backward(s, a, target, d, g, total);
            }
            b1 *= 0.9; b2 *= 0.999; t++;               /* Adam */
            for (Py_ssize_t k = 0; k < s->np; k++) {
                double gr = g[k] / count;
                m[k] = 0.9 * m[k] + 0.1 * gr;
                v[k] = 0.999 * v[k] + 0.001 * gr * gr;
                s->p[k] -= lr * (m[k] / (1 - b1)) / (sqrt(v[k] / (1 - b2)) + 1e-8);
            }
            if (PyErr_CheckSignals()) goto done;       /* allow Ctrl+C */
        }
        loss /= rows;
        if (verbose && (e % (epochs / 10 ? epochs / 10 : 1) == 0 || e == epochs - 1)) {
            char msg[96];
            PyOS_snprintf(msg, sizeof msg, "epoch %d/%d  loss %.6f", e + 1, epochs, loss);
            PySys_WriteStdout("%s\n", msg);
        }
    }
    result = PyFloat_FromDouble(loss);
done:
    PyMem_Free(X); PyMem_Free(y); PyMem_Free(a); PyMem_Free(d);
    PyMem_Free(g); PyMem_Free(m); PyMem_Free(v); PyMem_Free(order);
    return result;
}

static PyObject *ann_predict(ANN *s, PyObject *Xo) {
    if (s->task == AUTO) {
        PyErr_SetString(PyExc_RuntimeError, "train first or specify task");
        return NULL;
    }
    int ni = s->size[0], no = s->size[s->n - 1];
    Py_ssize_t rows, total = 0;
    for (int l = 0; l < s->n; l++) total += s->size[l];
    double *X = read_data(Xo, ni, &rows, 0);
    if (!X) return NULL;
    double *a = PyMem_Calloc(total, sizeof(double));
    PyObject *res = a ? PyList_New(rows) : PyErr_NoMemory();
    for (Py_ssize_t r = 0; res && r < rows; r++) {
        double *out = forward(s, X + r * ni, a);
        PyObject *item;
        if (no == 1) item = PyFloat_FromDouble(out[0]);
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

/* file: magic, {n, act, task}, sizes, weights (same-machine byte order) */
static PyObject *ann_save(ANN *s, PyObject *args) {
    PyObject *path;
    if (!PyArg_ParseTuple(args, "O&", PyUnicode_FSConverter, &path)) return NULL;
    FILE *f = fopen(PyBytes_AS_STRING(path), "wb");
    Py_DECREF(path);
    if (!f) return PyErr_SetFromErrno(PyExc_OSError);
    int head[3] = {s->n, s->act, s->task};
    int ok = fwrite("ANN1", 1, 4, f) == 4 && fwrite(head, sizeof(int), 3, f) == 3
          && fwrite(s->size, sizeof(int), s->n, f) == (size_t)s->n
          && fwrite(s->p, sizeof(double), s->np, f) == (size_t)s->np;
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
    if (fread(magic, 1, 4, f) != 4 || memcmp(magic, "ANN1", 4)
        || fread(head, sizeof(int), 3, f) != 3 || head[0] < 2 || head[0] > MAXL
        || head[1] < TANH || head[1] > SIGMOID
        || head[2] < AUTO || head[2] > REGRESSION) goto bad;
    s->n = head[0]; s->act = head[1]; s->task = head[2]; s->rng = 1;
    if (fread(s->size, sizeof(int), s->n, f) != (size_t)s->n) goto bad;
    for (int i = 0; i < s->n; i++)
        if (s->size[i] < 1 || s->size[i] > MAXN) goto bad;
    if ((s->task == MULTI && s->size[s->n - 1] < 2) ||
        (s->task == BINARY && s->size[s->n - 1] != 1)) {
        PyErr_SetString(PyExc_ValueError, "incompatible task and output width");
        goto fail;
    }
    if (build(s)) goto fail;
    if (fread(s->p, sizeof(double), s->np, f) != (size_t)s->np) goto bad;
    fclose(f);
    return (PyObject *)s;
bad:
    PyErr_SetString(PyExc_ValueError, "not a valid ann model file");
fail:
    fclose(f);
    Py_DECREF(s);
    return NULL;
}

static PyMethodDef methods[] = {
    {"train", (PyCFunction)(void (*)(void))ann_train, METH_VARARGS | METH_KEYWORDS,
     "train(X, y, epochs=1000, lr=0.01, batch=32, verbose=False) -> final loss"},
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

static PyMethodDef funcs[] = {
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
