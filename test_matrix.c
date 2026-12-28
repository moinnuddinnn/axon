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
    return 0;
}
