#include "axon_core.h"
#include "matrix.h"
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

static double ms(clock_t start) {
    return 1000.0*(clock()-start)/CLOCKS_PER_SEC;
}

int main(void) {
    enum { N=128, REPS=80 };
    AxMatrix x=ax_alloc(N,N), w=ax_alloc(N,N), y=ax_alloc(N,N);
    if (!x.data || !w.data || !y.data) return 1;
    for (int i=0;i<N*N;i++) {
        x.data[i]=(i%31-15)/31.0;
        w.data[i]=(i%13-6)/13.0;
    }
    for (int t=0;t<2;t++) {
        AxMatrix b=t ? ax_transpose(w) : w;
        ax_matmul(y,x,b);
        clock_t start=clock();
        for (int i=0;i<REPS;i++) ax_matmul(y,x,b);
        printf("%s %.4f ms checksum %.12g\n",t?"ABt":"AB",ms(start)/REPS,y.data[7]);
    }
    Axon model={0};
    int widths[]={N,N,N};
    double loss;
    if (axon_init(&model,widths,3,TANH,REGRESSION,42)) return 1;
    clock_t start=clock();
    if (axon_train(&model,x.data,w.data,N,12,.001,32,0,NULL,&loss)) return 1;
    printf("train %.3f ms loss %.12g\n",ms(start),loss);
    axon_free(&model);
    free(x.data); free(w.data); free(y.data);
    return 0;
}
