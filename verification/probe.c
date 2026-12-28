/* Test-only translation unit exposes internal intermediates without changing the ABI. */
#include "../axon_core.c"
#include <stdio.h>

static void emit(const double *x, ptrdiff_t n, double divisor) {
    for (ptrdiff_t i=0;i<n;i++) printf("%.17g ",x[i]/divisor);
    putchar('\n');
}

int main(void) {
    for (int task=BINARY; task<=REGRESSION; task++)
    for (int act=TANH; act<=SIGMOID; act++)
    for (int opt=AX_ADAM; opt<=AX_ADAMW; opt++) {
        int no=task==BINARY ? 1 : task==MULTI ? 3 : 2;
        int widths[]={2,9,5,no};
        Axon s={0};
        AxOptions config={opt,3,.003,0,0,opt==AX_ADAMW ? .01 : 0};
        if (axon_init(&s,widths,4,act,task,93) || axon_prepare(&s,config,1)) return 1;
        double x[]={.2,.7,-.6,.1,.4,-.2};
        double y[]={1,0,0,0,1,0,0,0,1};
        double a[57],d[57],g[128];
        if (s.np>128) return 2;
        emit(s.p,s.np,1);
        for (int step=0;step<3;step++) {
            memcpy(a,x,sizeof x);
            double *out=forward(&s,a,3,d+48,d+6);
            if (!out) return 3;
            emit(a+6,27,1);
            emit(a+33,15,1);
            emit(d+48,3*no,1);
            emit(out,3*no,1);
            double loss=0;
            for (int i=0;i<3;i++)
                loss+=loss_and_delta(&s,no,out+i*no,y+i*no,d+48+i*no);
            emit(&loss,1,3);
            if (backward(&s,a,d,g,48,3)) return 4;
            emit(g,s.np,3);
            if (axon_update(&s,g,3)) return 5;
            emit(s.p,s.np,1);
        }
        axon_free(&s);
    }
    return 0;
}
