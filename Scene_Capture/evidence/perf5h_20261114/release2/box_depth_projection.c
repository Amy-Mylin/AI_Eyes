/* 同一帧原始Z16投影至彩色视野，保持标定检查和最近表面规则。 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>

int project_depth(const uint16_t *depth, int dh, int dw, const double *k,
                  float scale, int h, int w, float *output) {
    const double *r = k + 8;
    const double *t = k + 17;
    int uncertain = 0;
    for (size_t i = 0; i < (size_t)h*w; i++) output[i] = INFINITY;
    for (int y = 0; y < dh; y++) {
        for (int x = 0; x < dw; x++) {
            float z = (float)depth[(size_t)y*dw+x] * scale;
            if (!(z >= .2f && z <= 8.f)) continue;
            double px = ((double)x-k[2])*(double)z/k[0];
            double py = ((double)y-k[3])*(double)z/k[1];
            double cx = ((px*r[0]+py*r[1])+(double)z*r[2])+t[0];
            double cy = ((px*r[3]+py*r[4])+(double)z*r[5])+t[1];
            double cz = ((px*r[6]+py*r[7])+(double)z*r[8])+t[2];
            if (!(cz > 0.)) continue;
            double u = cx*k[4]/cz+k[6];
            double v = cy*k[5]/cz+k[7];
            if(!isfinite(u)||!isfinite(v)){uncertain=1;continue;}
            /* 浮点舍入恰处像素边界时回退既有投影，避免边界像素变化。 */
            if (fabs((u-floor(u))-.5) < 1e-10 || fabs((v-floor(v))-.5) < 1e-10) uncertain=1;
            double rounded_x=nearbyint(u),rounded_y=nearbyint(v);
            if(!(rounded_x>=0.&&rounded_x<w&&rounded_y>=0.&&rounded_y<h))continue;
            int ix=(int)rounded_x,iy=(int)rounded_y;
            size_t at = (size_t)iy*w+ix;
            float value=(float)cz;
            if (value < output[at]) output[at]=value;
        }
    }
    for (size_t i = 0; i < (size_t)h*w; i++) if (!isfinite(output[i])) output[i]=0.f;
    return uncertain;
}
