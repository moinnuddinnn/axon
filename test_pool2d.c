#include "pool2d.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static double loss(AxTensor x, AxTensor y, AxTensor dy, AxPool2D p) {
    assert(!ax_pool2d_forward(y, x, p));
    double sum = 0;
    for (size_t i = 0; i < y.count; ++i) sum += y.data[i]*dy.data[i];
    return sum;
}

static void check(AxPool2D p, size_t *values, size_t *gradients) {
    size_t dims[] = {2, 2, 4, 5}, s[4];
    AxTensor x = ax_tensor_alloc(4, dims), dx = ax_tensor_alloc(4, dims);
    assert(x.data && dx.data && !ax_pool2d_shape(x, p, s));
    assert(s[0]==2 && s[1]==2 && s[2]==1+(4-p.kh)/p.sh && s[3]==1+(5-p.kw)/p.sw);
    AxTensor y = ax_tensor_alloc(4, s), dy = ax_tensor_alloc(4, s);
    assert(y.data && dy.data);
    for (int i = 0; i < 80; ++i) {
        x.data[i] = ((37*i)%83 - 45)/8.0;
        dx.data[i] = 99;
    }
    assert(!ax_pool2d_forward(y, x, p));
    for (size_t i = 0; i < y.count; ++i) {
        size_t plane = i/(s[2]*s[3]), r = i/s[3]%s[2]*p.sh, c = i%s[3]*p.sw;
        double sum = 0, best = -INFINITY;
        for (size_t j = 0; j < 20; ++j) {
            if (j/5 < r || j/5 >= r+p.kh || j%5 < c || j%5 >= c+p.kw) continue;
            double v = x.data[20*plane+j];
            if (v > best) best = v;
            sum += v;
        }
        assert(y.data[i] == (p.mode == AX_POOL_MAX ? best : sum/(p.kh*p.kw)));
        dy.data[i] = ((int)(i%11)-5)/4.0;
    }
    *values += y.count;
    assert(!ax_pool2d_backward(dx, x, dy, p));
    const double h = 1.0/1024;
    for (size_t i = 0; i < x.count; ++i) {
        double v = x.data[i];
        x.data[i] = v+h;
        double plus = loss(x,y,dy,p);
        x.data[i] = v-h;
        double minus = loss(x,y,dy,p);
        x.data[i] = v;
        assert(fabs(dx.data[i] - (plus-minus)/(2*h)) < 1e-8);
    }
    *gradients += x.count;
    free(x.data); free(dx.data); free(y.data); free(dy.data);
}

int main(void) {
    double a[] = {-3,-3,-4,-5,-6,-7,-8,-9,-10}, g[9], u[] = {1,2,3,4};
    AxTensor x = ax_tensor_view(a,9,4,(size_t[]){1,1,3,3});
    AxTensor dx = ax_tensor_view(g,9,4,x.shape);
    AxTensor dy = ax_tensor_view(u,4,4,(size_t[]){1,1,2,2});
    AxPool2D p = {2,2,1,1,AX_POOL_MAX};
    assert(!ax_pool2d_backward(dx,x,dy,p) && g[0]==1 && g[1]==2);
    a[4] = 10;
    assert(!ax_pool2d_backward(dx,x,dy,p) && g[4]==10 && g[0]==0);
    assert(ax_pool2d_backward(x,x,dy,p) && a[4]==10);
    assert(ax_pool2d_backward(dx,x,x,p) && g[4]==10);
    assert(ax_pool2d_forward(ax_tensor_view(a+1,4,4,dy.shape),x,p));
    assert(ax_pool2d_forward(dy,x,(AxPool2D){2,2,0,1,AX_POOL_AVG}));
    assert(ax_pool2d_forward(dy,x,(AxPool2D){4,2,1,1,AX_POOL_MAX}));
    assert(ax_pool2d_forward(dy,x,(AxPool2D){2,2,1,1,99}) && u[0]==1);
    size_t values = 0, gradients = 0, cases = 0;
    for (int mode = 0; mode < 2; ++mode)
    for (size_t h = 1; h <= 4; ++h)
    for (size_t w = 1; w <= 5; ++w)
    for (size_t sh = 1; sh <= 3; ++sh)
    for (size_t sw = 1; sw <= 3; ++sw) {
        check((AxPool2D){h,w,sh,sw,mode}, &values, &gradients);
        ++cases;
    }
    printf("%zu pooling outputs and %zu gradients passed across %zu configurations\n",
           values, gradients, cases);
}
