/* 单遍完成原生深度到彩色光学系投影；同像素保留最近的正深度。 */
#include <math.h>
#include <stdint.h>

void project_z16(const uint16_t *depth, int dh, int dw,
                 float *dest, int ch, int cw, float scale,
                 const double *dk, const double *ck, const double *r, const double *t) {
    for (int v=0; v<dh; ++v) {
        for (int u=0; u<dw; ++u) {
            const float zz = depth[v*dw+u]*scale;
            if (zz < 0.2f || zz > 8.0f) continue;
            const double x = (u-dk[2])*zz/dk[0], y = (v-dk[5])*zz/dk[4];
            const double zc = (x*r[6]+y*r[7]+zz*r[8])+t[2];
            if (zc<=0) continue;
            const double xc=(x*r[0]+y*r[1]+zz*r[2])+t[0];
            const double yc=(x*r[3]+y*r[4]+zz*r[5])+t[1];
            const double pu=nearbyint(xc*ck[0]/zc+ck[2]);
            const double pv=nearbyint(yc*ck[4]/zc+ck[5]);
            if (!(pu>=0 && pu<cw && pv>=0 && pv<ch)) continue;
            const int p=(int)pv*cw+(int)pu;
            if (dest[p]==0 || zc<dest[p]) dest[p]=(float)zc;
        }
    }
}
