/* 首先求候选纵深截面的宽松下上限，保留边沿各一层，计数仍按原逐点双精度判据。 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <stdlib.h>
#include <omp.h>

static int slab(double origin, double delta, double minimum, double maximum,
                double *first, double *last) {
    if (delta == 0) return origin >= minimum && origin <= maximum;
    const double a=(minimum-origin)/delta, b=(maximum-origin)/delta;
    *first=fmax(*first,fmin(a,b));*last=fmin(*last,fmax(a,b));
    return *last + 1e-12 >= *first;
}

void count_rays(const double *x, const double *y, const double *z, size_t points,
                double ox, double oy, double oz, double left, double near,
                double cell, double body_height, int levels, int rows, int cols,
                int workers, int32_t *counts) {
    const double right=left+cols*cell;
    const size_t size=(size_t)rows*cols*levels*3;
    int32_t *bins=calloc(size*workers,sizeof(int32_t));
    /* 开发基准的分配失败须显式终止，禁止把全零数组返回为正常结果。 */
    if (!bins) abort();
    #pragma omp parallel num_threads(workers)
    {
        int32_t *acc=bins+size*omp_get_thread_num();
        #pragma omp for schedule(static)
        for (size_t i=0;i<points;++i) {
            const double dz=z[i]-oz, adz=fabs(dz);
            if (adz<=1e-9) continue;
            const double dx=x[i]-ox,dy=y[i]-oy;
            double first=0,last=1.0-cell/(2*adz);
            const double end=last;
            if (end<=0 || !slab(ox,dx,left,right,&first,&last) ||
                !slab(oy,dy,0,body_height,&first,&last)) continue;
            const double za=oz+dz*first,zb=oz+dz*last;
            int lo=(int)fmax(0,floor((fmin(za,zb)-near)/cell-.5)-1);
            int hi=(int)fmin(rows-1,ceil((fmax(za,zb)-near)/cell-.5)+1);
            for (int j=lo;j<=hi;++j) {
                const double q=((near+(j+.5)*cell)-oz)/dz;
                if (!(q>0 && q<end)) continue;
                const double px=ox+q*dx,py=oy+q*dy;
                const double c=(px-left)/cell,h=py/cell;
                if (!(c>=0 && c<cols && h>=0 && h<levels && py<body_height)) continue;
                const int ci=(int)c,li=(int)h,sub=(int)((c-ci)*3);
                acc[(((size_t)li*rows+j)*cols+ci)*3+(sub<2?sub:2)]++;
            }
        }
    }
    for (int w=0;w<workers;++w)
        for (size_t k=0;k<size;++k) counts[k]+=bins[size*w+k];
    free(bins);
}
