#include "matrix.h"
#include <assert.h>
#include <stdint.h>
#include <stdlib.h>

int main(void) {
    double x[] = {1,2,3,4,5,6}, bias[] = {1,2}, scale[] = {2,3}, sum[2];
    AxMatrix a = ax_view(x,2,3), dst = ax_alloc(2,2);
    assert(!ax_alloc(SIZE_MAX,2).data);
    assert(ax_matmul(dst,a,a) != 0);
    assert(ax_matmul(dst,a,ax_transpose(a)) == 0);
    assert(dst.data[0]==14 && dst.data[1]==32 && dst.data[2]==32 && dst.data[3]==77);
    assert(ax_add(dst,a) != 0);
    assert(ax_add(dst,ax_view(bias,1,2)) == 0);
    assert(ax_mul(dst,ax_view(scale,2,1)) == 0);
    assert(ax_colsum(ax_view(sum,1,2),dst) == 0);
    assert(sum[0]==129 && sum[1]==305);
    free(dst.data);
    /* Cross a 64-column boundary and exercise scalar tails. */
    for (int t=0; t<4; t++) {
        double left[7*13], right[13*75], output[7*75];
        for (int i=0;i<7*13;i++) left[i]=i%9-3;
        for (int i=0;i<13*75;i++) right[i]=i%7-4;
        AxMatrix l=t&1 ? ax_transpose(ax_view(left,13,7)) : ax_view(left,7,13);
        AxMatrix r=t&2 ? ax_transpose(ax_view(right,75,13)) : ax_view(right,13,75);
        assert(!ax_matmul(ax_view(output,7,75),l,r));
        for (int i=0;i<7;i++) for (int j=0;j<75;j++) {
            double expect=0;
            for (int k=0;k<13;k++) expect+=left[i*l.rs+k*l.cs]*right[k*r.rs+j*r.cs];
            assert(output[i*75+j]==expect);
        }
    }
    return 0;
}
