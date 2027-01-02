/* Test-only fixed shapes. Read flat float64 fixtures from stdin and emit
   forward values and vector-Jacobian products in row-major order. */
#include "conv2d.h"
#include "pool2d.h"
#include <stdio.h>

static int read_values(AxTensor t) {
    for (size_t i = 0; i < t.count; ++i)
        if (scanf("%lf", t.data + i) != 1) return -1;
    return 0;
}

static void emit(AxTensor t) {
    for (size_t i = 0; i < t.count; ++i)
        printf("%.17g%c", t.data[i], i+1 == t.count ? '\n' : ' ');
}

int main(void) {
    double x[240], w[36], b[3], z[720], y[720], dy[720], dz[720];
    double dx[240], dw[36], db[3];
    AxTensor X = ax_tensor_view(x,240,4,(size_t[]){2,2,6,10});
    AxTensor W = ax_tensor_view(w,36,4,(size_t[]){3,2,2,3});
    AxTensor B = ax_tensor_view(b,3,1,(size_t[]){3});
    AxTensor DX = ax_tensor_view(dx,240,4,X.shape);
    AxTensor DW = ax_tensor_view(dw,36,4,W.shape);
    AxTensor DB = ax_tensor_view(db,3,1,B.shape);
    int sh,sw,ph,pw,step,avg,bias;
    while (scanf("%d",&sh)==1) {
        if (scanf("%d%d%d%d%d%d",&sw,&ph,&pw,&step,&avg,&bias)!=6) return 1;
        AxConv2D c = {sh,sw,ph,pw};
        AxPool2D p = {2,2,step,step,avg ? AX_POOL_AVG : AX_POOL_MAX};
        size_t s[4];
        if (read_values(X) || read_values(W) || read_values(B) ||
            ax_conv2d_shape(X,W,c,s)) return 2;
        AxTensor Z = ax_tensor_view(z,720,4,s);
        AxTensor DZ = ax_tensor_view(dz,720,4,s);
        if (ax_conv2d_forward(Z,X,W,bias ? &B : NULL,c) ||
            ax_pool2d_shape(Z,p,s)) return 3;
        AxTensor Y = ax_tensor_view(y,720,4,s);
        AxTensor DY = ax_tensor_view(dy,720,4,s);
        if (!DY.data || read_values(DY) || ax_pool2d_forward(Y,Z,p) ||
            ax_pool2d_backward(DZ,Z,DY,p) ||
            ax_conv2d_backward(DX,DW,bias ? &DB : NULL,X,W,DZ,c)) return 4;
        emit(Z); emit(Y); emit(DZ); emit(DX); emit(DW);
        if (bias) emit(DB);
    }
    return feof(stdin) ? 0 : 5;
}
