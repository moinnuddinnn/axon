#include "axon_core.h"
#include <assert.h>
#include <math.h>

int main(void) {
    Axon net = {0};
    int shape[] = {2, 8, 1};
    double x[] = {0,0, 0,1, 1,0, 1,1}, y[] = {0,1,1,0};
    double loss, scratch[11];
    assert(axon_init(&net, shape, 3, TANH, BINARY, 42) == AX_OK);
    assert(axon_train(&net,x,y,4,1000,0.05,4,0,NULL,&loss) == AX_OK);
    assert(loss < 0.01);
    for (int i=0; i<4; ++i) {
        double *out = axon_forward(&net, x+2*i, scratch);
        assert(out && fabs(out[0]-y[i]) < 0.01);
    }
    net.p[net.np-1] = 1000;
    assert(axon_train(&net,x,y,1,1,0.01,1,0,NULL,&loss) == AX_OK);
    assert(loss > 900);
    axon_free(&net);
    return 0;
}
