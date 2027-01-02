#include "conv2d.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static double objective(AxTensor y, AxTensor dy, AxTensor x, AxTensor w,
                        const AxTensor *bias, AxConv2D cfg) {
    assert(!ax_conv2d_forward(y, x, w, bias, cfg));
    double sum = 0;
    for (size_t i = 0; i < y.count; ++i) sum += y.data[i] * dy.data[i];
    return sum;
}

static size_t gradients(AxTensor y, AxTensor x, AxTensor w,
                        const AxTensor *bias, AxConv2D cfg) {
    AxTensor dy = ax_tensor_alloc(4, y.shape);
    AxTensor params[] = {x, w, {0}};
    if (bias) params[2] = *bias;
    AxTensor grads[] = {ax_tensor_alloc(4, x.shape), ax_tensor_alloc(4, w.shape),
                        ax_tensor_alloc(1, w.shape)};
    assert(dy.data && grads[0].data && grads[1].data && grads[2].data);
    for (size_t i = 0; i < dy.count; ++i)
        dy.data[i] = ((int)((7*i + i/5) % 19) - 9) / 8.0;
    for (size_t k = 0; k < 3; ++k)
        for (size_t i = 0; i < grads[k].count; ++i) grads[k].data[i] = 123;
    assert(!ax_conv2d_backward(grads[0], grads[1], bias ? &grads[2] : NULL,
                               x, w, dy, cfg));
    /* Binary fractions keep the central difference exact for these fixtures. */
    const double h = 1.0 / 1024;
    size_t checked = 0;
    for (size_t k = 0; k < 3; ++k) {
        for (size_t i = 0; i < params[k].count; ++i) {
            double *p = params[k].data + i, saved = *p;
            *p = saved + h;
            double plus = objective(y, dy, x, w, bias, cfg);
            *p = saved - h;
            double minus = objective(y, dy, x, w, bias, cfg);
            *p = saved;
            assert(grads[k].data[i] == (plus - minus) / (2*h));
            ++checked;
        }
        free(grads[k].data);
    }
    free(dy.data);
    return checked;
}

static void reject_invalid(void) {
    double data[] = {1,2,3,4,5,6,7,8};
    size_t shape[] = {1,1,1,1};
    AxTensor x = ax_tensor_view(data, 1, 4, shape);
    AxTensor w = ax_tensor_view(data+1, 1, 4, shape);
    AxTensor dy = ax_tensor_view(data+2, 1, 4, shape);
    AxTensor dx = ax_tensor_view(data+3, 1, 4, shape);
    AxTensor dw = ax_tensor_view(data+4, 1, 4, shape);
    AxTensor db = ax_tensor_view(data+5, 1, 1, shape);
    AxTensor bad = ax_tensor_view(data+6, 2, 4, (size_t[]){1,1,1,2});
    AxConv2D cfg = {1,1,0,0};
    assert(ax_conv2d_backward(dx,dw,&db,x,w,bad,cfg));
    assert(ax_conv2d_backward(bad,dw,&db,x,w,dy,cfg));
    assert(ax_conv2d_backward(dx,bad,&db,x,w,dy,cfg));
    assert(ax_conv2d_backward(dx,dw,&bad,x,w,dy,cfg));
    assert(ax_conv2d_backward(dx,dx,&db,x,w,dy,cfg));
    assert(ax_conv2d_backward(dx,dy,&db,x,w,dy,cfg));
    assert(ax_conv2d_backward(dx,dw,&db,x,w,dy,(AxConv2D){1,0,0,0}));
    AxTensor alias = ax_tensor_view(dw.data, 1, 1, shape);
    assert(ax_conv2d_backward(dx,dw,&alias,x,w,dy,cfg));
    for (int i = 0; i < 8; ++i) assert(data[i] == i+1);
    assert(!ax_conv2d_backward(dx,dw,&db,x,w,dy,cfg));
    assert(data[3] == 6 && data[4] == 3 && data[5] == 3);
}


/* Independent scatter reference with signed coordinates and exact dyadic data. */
static size_t compare(int sh, int sw, int ph, int pw, int with_bias, size_t *checks) {
    int h = (4 + 2*ph - 2)/sh + 1, width = (5 + 2*pw - 3)/sw + 1;
    AxTensor x = ax_tensor_alloc(4, (size_t[]){2, 2, 4, 5});
    AxTensor w = ax_tensor_alloc(4, (size_t[]){3, 2, 2, 3});
    double bias[] = {0.5, -1, 2};
    AxTensor b = ax_tensor_view(bias, 3, 1, (size_t[]){3});
    for (int i = 0; i < 80; ++i) x.data[i] = (i%13 - 6)/4.0;
    for (int i = 0; i < 36; ++i) w.data[i] = (i%11 - 5)/8.0;
    AxConv2D cfg = {sh, sw, ph, pw};
    size_t s[4];
    assert(!ax_conv2d_shape(x, w, cfg, s));
    assert(s[0]==2 && s[1]==3 && s[2]==(size_t)h && s[3]==(size_t)width);
    AxTensor dst = ax_tensor_alloc(4, s);
    double ref[2][3][8][9] = {0};
    for (int n = 0; n < 2; ++n)
    for (int o = 0; o < 3; ++o)
    for (int c = 0; c < 2; ++c)
    for (int r = 0; r < 4; ++r)
    for (int k = 0; k < 5; ++k)
    for (int i = 0; i < 2; ++i)
    for (int j = 0; j < 3; ++j) {
        int y = r + ph - i, z = k + pw - j;
        if (y < 0 || z < 0 || y%sh || z%sw || y/sh >= h || z/sw >= width) continue;
        ref[n][o][y/sh][z/sw] += x.data[40*n+20*c+5*r+k] * w.data[12*o+6*c+3*i+j];
    }
    assert(!ax_conv2d_forward(dst, x, w, with_bias ? &b : NULL, cfg));
    size_t total = 0;
    for (int n = 0; n < 2; ++n)
    for (int o = 0; o < 3; ++o)
    for (int y = 0; y < h; ++y)
    for (int z = 0; z < width; ++z)
        assert(dst.data[total++] == ref[n][o][y][z] + (with_bias ? bias[o] : 0));
    *checks += gradients(dst, x, w, with_bias ? &b : NULL, cfg);
    free(dst.data);
    free(w.data);
    free(x.data);
    return total;
}

int main(void) {
    reject_invalid();
    size_t count = 0, checks = 0;
    for (int sh = 1; sh <= 3; ++sh)
    for (int sw = 1; sw <= 3; ++sw)
    for (int ph = 0; ph <= 2; ++ph)
    for (int pw = 0; pw <= 3; ++pw)
    for (int b = 0; b <= 1; ++b)
        count += compare(sh, sw, ph, pw, b, &checks);

    double a[] = {1,2,3,4,5}, filter[] = {1,2,3,4}, out[] = {-1};
    AxTensor x = ax_tensor_view(a, 5, 4, (size_t[]){1,1,2,2});
    AxTensor w = ax_tensor_view(filter, 4, 4, x.shape);
    AxTensor d = ax_tensor_view(out, 1, 4, (size_t[]){1,1,1,1});
    AxConv2D cfg = {1,1,0,0};
    size_t s[4];
    assert(ax_conv2d_shape(x, w, (AxConv2D){0,1,0,0}, s));
    assert(ax_conv2d_shape(x, w, (AxConv2D){1,1,SIZE_MAX,0}, s));
    assert(ax_conv2d_shape(x, w, (AxConv2D){1,1,0,SIZE_MAX/3}, s));
    assert(ax_conv2d_shape(d, w, cfg, s));
    assert(ax_conv2d_shape(x, ax_tensor_reshape(w,4,(size_t[]){1,2,1,2}), cfg, s));
    assert(ax_conv2d_forward(d,x,w,&x,cfg));
    assert(ax_conv2d_forward(d,x,d,NULL,cfg));
    assert(ax_conv2d_forward(ax_tensor_view(a+1,4,4,x.shape),x,d,NULL,cfg));
    assert(out[0] == -1 && a[1] == 2);
    assert(!ax_conv2d_forward(d,x,w,NULL,cfg) && out[0] == 30);
    printf("%zu Conv2D outputs matched across 216 configurations\n", count);
    printf("%zu Conv2D gradients matched central differences\n", checks);
    return 0;
}
