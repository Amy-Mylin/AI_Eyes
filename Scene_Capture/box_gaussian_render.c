/* 高斯按深度排序。各线程只合成自己的像素行，颜色残差在末尾归并。 */
#include <math.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

int splat(int n, float *s, const unsigned char *target, int w, int h,
          int fit, unsigned char *output) {
    const int pixels = w*h;
    int threads = 1;
#ifdef _OPENMP
    threads = omp_get_max_threads();
    if (threads > 4) threads = 4;
#endif
    float *trans = malloc(sizeof(float)*pixels);
    float *rgb = calloc(3*pixels, sizeof(float));
    float *grad = fit && n ? calloc((size_t)threads*n*4, sizeof(float)) : NULL;
    if (!trans || !rgb || (fit && n && !grad)) {
        free(trans); free(rgb); free(grad); return -1;
    }
    /* 在截断范围 [0,9] 查表，同一输入的前后两个渲染阶段使用相同权重。 */
    float alpha_lut[4097];
    for (int k=0;k<=4096;k++) alpha_lut[k]=.8f*expf(-4.5f*k/4096.f);
    int covered=0, band;
#pragma omp parallel for num_threads(threads) reduction(+:covered)
    for (band=0;band<threads;band++) {
        int y0=h*band/threads, y1=h*(band+1)/threads;
        for (int pass=0;pass<=fit;pass++) {
            for (int j=y0*w;j<y1*w;j++) trans[j]=1.f;
            for (int i=0;i<n;i++) {
                float *a=s+10*i;
                if (a[1]+a[6]<y0-1 || a[1]-a[6]>=y1) continue;
                int top=fmaxf(y0,floorf(a[1]-a[6])), bottom=fminf(y1-1,ceilf(a[1]+a[6]));
                int left=fmaxf(0,floorf(a[0]-a[5])), right=fminf(w-1,ceilf(a[0]+a[5]));
                float residual[3]={0},mass=0;
                for (int y=top;y<=bottom;y++) {
                    float dy=y-a[1], cross=2.f*a[3]*dy, vertical=a[4]*dy*dy;
                    for (int x=left;x<=right;x++) {
                        int j=y*w+x;
                        if (trans[j]<.003f) continue;
                        float dx=x-a[0], q=(a[2]*dx+cross)*dx+vertical;
                        if (q>9.f) continue;
                        int k=(int)(fmaxf(0.f,q)*(4096.f/9.f)+.5f);
                        float alpha=alpha_lut[k], weight=trans[j]*alpha;
                        trans[j]*=1.f-alpha;
                        if (!pass) {
                            for (int c=0;c<3;c++) rgb[3*j+c]+=weight*a[7+c];
                        } else {
                            mass+=weight;
                            for (int c=0;c<3;c++) residual[c]+=weight*(target[3*j+c]-rgb[3*j+c]);
                        }
                    }
                }
                if (pass && mass>0) {
                    float *g=grad+4*((size_t)band*n+i);
                    memcpy(g,residual,3*sizeof(float)); g[3]=mass;
                }
            }
        }
        for (int j=y0*w;j<y1*w;j++) {
            covered+=trans[j]<.5f;
            for(int c=0;c<3;c++) output[3*j+c]=(unsigned char)fminf(255,rgb[3*j+c]+.5f);
        }
    }
    if(fit) {
        for(int i=0;i<n;i++) {
            float sum[4]={0};
            for(int band=0;band<threads;band++) {
                float *g=grad+4*((size_t)band*n+i);
                for(int k=0;k<4;k++) sum[k]+=g[k];
            }
            if(sum[3]>.1f) for(int c=0;c<3;c++)
                s[10*i+7+c]=fminf(255,fmaxf(0,s[10*i+7+c]+.25f*sum[c]/sum[3]));
        }
    }
    free(trans); free(rgb); free(grad); return covered;
}

