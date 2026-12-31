#include "axon_core.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <string.h>

/* One full SGD batch returns the pre-update loss. Restore the weights
   and RNG before each perturbation so dropout uses exactly the same mask. */
static double x[]={.2,.7,-.6,.1,.4,-.2};
static double labels[]={1,0,1};
static double classes[]={1,0,0,0,1,0,0,0,1};
static double targets[]={.2,.5,-.3,.4,.7,-.4};

static const double *target(int task) {
    return task==BINARY ? labels : task==MULTI ? classes : targets;
}

static double probe(Axon *s, double *base, uint64_t rng, int index, double step) {
    memcpy(s->p,base,s->np*sizeof(double));
    s->rng=rng;
    s->p[index]+=step;
    double loss;
    AxOptions options={AX_SGD,3,1,0,0,0};
    assert(axon_train_options(s,x,target(s->task),3,1,options,1,0,NULL,&loss)==AX_OK);
    return loss;
}

int main(void) {
    int checked=0;
    double worst=0;
    for (int task=BINARY;task<=REGRESSION;task++) {
        for (int act=TANH;act<=SIGMOID;act++) {
            Axon s={0};
            int shape[]={2,9,5,task==BINARY ? 1 : task==MULTI ? 3 : 2};
            assert(axon_init(&s,shape,4,act,task,71)==AX_OK);
            s.activation[2]=TANH;
            s.dropout[1]=.2;
            double base[128], grad[128];
            assert(s.np<=128);
            memcpy(base,s.p,s.np*sizeof(double));
            uint64_t rng=s.rng;
            probe(&s,base,rng,0,0);
            for (int k=0;k<s.np;k++) grad[k]=base[k]-s.p[k];
            for (int k=0;k<s.np;k++) {
                double plus=probe(&s,base,rng,k,1e-5);
                double minus=probe(&s,base,rng,k,-1e-5);
                double error=fabs(grad[k]-(plus-minus)/2e-5);
                assert(error<1e-7);
                worst=fmax(worst,error);
                checked++;
            }
            /* The inspection API always evaluates without dropout. */
            memcpy(s.p,base,s.np*sizeof(double));
            memset(grad,0,sizeof(grad));
            assert(axon_gradients(&s,x,target(task),3,grad)==AX_OK);
            s.dropout[1]=0;
            for (int k=0;k<s.np;k++) {
                double plus=probe(&s,base,rng,k,1e-5);
                double minus=probe(&s,base,rng,k,-1e-5);
                double error=fabs(grad[k]-(plus-minus)/2e-5);
                assert(error<1e-7);
                worst=fmax(worst,error);
                checked++;
            }
            axon_free(&s);
        }
    }
    printf("%d gradient checks, maximum absolute error %.4g\n",checked,worst);
}
