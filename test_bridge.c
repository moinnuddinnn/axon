#include "dense_bridge.h"
#include "conv2d.h"
#include "pool2d.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

static const AxConv2D conv = {1,1,0,0};
static double loss(Axon *s, AxTensor x, AxTensor w, AxTensor b, AxTensor z,
                   AxTensor f, AxPool2D p, AxTensor target) {
    assert(!ax_conv2d_forward(z,x,w,&b,conv));
    assert(!ax_pool2d_forward(f,z,p));
    double scratch[16], sum = 0;
    for (int i = 0; i < 2; ++i) {
        double *out = axon_forward(s,f.data+i*8,scratch);
        assert(out);
        for (int j = 0; j < 2; ++j) {
            double e = out[j]-target.data[i*2+j];
            sum += e*e;
        }
    }
    return sum/4;
}

static size_t check(AxPoolMode mode, int hidden) {
    Axon s = {0};
    int sizes[] = {8,hidden ? 4 : 2,2};
    assert(axon_init(&s,sizes,hidden ? 3 : 2,TANH,REGRESSION,71)==AX_OK);
    double pixels[32], weights[] = {.2,.1,.3,.4,-.1,-.3,-.2,-.1};
    double bias[] = {.1,-.2}, labels[] = {.4,-.1,.3,.7};
    for (int i=0; i<32; ++i) pixels[i]=(i-14)/32.0;
    AxTensor x = ax_tensor_view(pixels,32,4,(size_t[]){2,1,4,4});
    AxTensor w = ax_tensor_view(weights,8,4,(size_t[]){2,1,2,2});
    AxTensor b = ax_tensor_view(bias,2,1,(size_t[]){2});
    AxTensor t = ax_tensor_view(labels,4,2,(size_t[]){2,2});
    double maps[36], pooled[16], dmaps[36], df[16], gx[32], gw[8], gb[2], gp[46], ref[46];
    AxTensor z = ax_tensor_view(maps,36,4,(size_t[]){2,2,3,3});
    AxTensor f = ax_tensor_view(pooled,16,4,(size_t[]){2,2,2,2});
    AxTensor dz = ax_tensor_view(dmaps,36,4,z.shape);
    AxTensor dx = ax_tensor_view(gx,32,4,x.shape);
    AxTensor dw = ax_tensor_view(gw,8,4,w.shape);
    AxTensor db = ax_tensor_view(gb,2,1,b.shape);
    AxTensor g = ax_tensor_view(gp,46,1,(size_t[]){(size_t)s.np});
    AxTensor flat = ax_tensor_view(df,16,2,(size_t[]){2,8});
    AxTensor d = ax_tensor_reshape(flat,4,f.shape);
    assert(d.data == df && ax_tensor_flatten(f).data == pooled);
    AxPool2D p = {2,2,1,1,mode};
    double before = loss(&s,x,w,b,z,f,p,t);
    assert(ax_dense_gradients(&s,f,t,g,flat)==AX_INVALID);
    assert(ax_dense_gradients(&s,f,t,g,f)==AX_INVALID);
    assert(ax_dense_gradients(&s,f,t,g,d)==AX_OK);
    assert(axon_gradients(&s,pooled,labels,2,ref)==AX_OK);
    assert(!memcmp(ref,gp,g.count*sizeof(double)));
    assert(!ax_pool2d_backward(dz,z,d,p));
    assert(!ax_conv2d_backward(dx,dw,&db,x,w,dz,conv));

    AxTensor params[] = {x,w,b,ax_tensor_view(s.p,g.count,1,g.shape)};
    AxTensor grads[] = {dx,dw,db,g};
    size_t count = 0;
    for (int k=0; k<4; ++k) {
        for (size_t i=0; i<params[k].count; ++i) {
            double *v = params[k].data+i, old = *v, h = 1e-5;
            *v = old+h;
            double plus = loss(&s,x,w,b,z,f,p,t);
            *v = old-h;
            double minus = loss(&s,x,w,b,z,f,p,t);
            *v = old;
            assert(fabs((plus-minus)/(2*h)-grads[k].data[i]) < 1e-7);
            ++count;
        }
    }
    for (int k=1; k<4; ++k)
        for (size_t i=0; i<params[k].count; ++i)
            params[k].data[i] -= .01*grads[k].data[i];
    assert(loss(&s,x,w,b,z,f,p,t) < before);
    axon_free(&s);
    return count;
}

int main(void) {
    size_t total = 0;
    for (int hidden=0; hidden<=1; ++hidden) {
        total += check(AX_POOL_MAX,hidden);
        total += check(AX_POOL_AVG,hidden);
    }
    printf("%zu end-to-end gradients matched and all 4 updates reduced loss\n",total);
}
