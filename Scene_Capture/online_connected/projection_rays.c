/* 固定标定只计算一次每个原深度像素的射线。舍入边界回到逐项计算。 */
#include <math.h>
#include <stdint.h>
#include <stddef.h>
#include <string.h>

void make_rays(double *rays,int h,int w,const double *k) {
    const double *r=k+8;
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        double ax=((double)x-k[2])/k[0],ay=((double)y-k[3])/k[1];
        double *ray=rays+3*((size_t)y*w+x);
        for(int j=0;j<3;j++)ray[j]=(ax*r[3*j]+ay*r[3*j+1])+r[3*j+2];
    }
}

static int close_depth_rounding(double z,float rounded) {
    uint32_t bits;
    memcpy(&bits,&rounded,sizeof(bits));
    if((double)rounded<=z)bits++;else bits--;
    float neighbor;
    memcpy(&neighbor,&bits,sizeof(bits));
    return fabs(z-((double)rounded+(double)neighbor)*.5)<2e-13*(1.+fabs(z));
}

int project_rays(const uint16_t *input,const double *rays,int dh,int dw,const double *k,
                 float scale,int h,int w,float *output) {
    const double *r=k+8,*t=k+17;int uncertain=0;
    for(size_t i=0;i<(size_t)h*w;i++)output[i]=INFINITY;
    for(int y=0;y<dh;y++)for(int x=0;x<dw;x++){
        size_t idx=(size_t)y*dw+x;float raw=(float)input[idx]*scale;
        if(!(raw>=.2f && raw<=8.f))continue;
        const double *ray=rays+idx*3;double z=raw,cz=z*ray[2]+t[2];
        if(!(cz>0.))continue;
        double reciprocal=1./cz;
        double u=(z*ray[0]+t[0])*k[4]*reciprocal+k[6];
        double v=(z*ray[1]+t[1])*k[5]*reciprocal+k[7];
        if(!isfinite(u)||!isfinite(v)){uncertain=1;continue;}
        double ix=nearbyint(u),iy=nearbyint(v);float value=(float)cz;
        if(fabs(.5-fabs(u-ix))<1e-8 || fabs(.5-fabs(v-iy))<1e-8 || close_depth_rounding(cz,value)){
            double px=((double)x-k[2])*z/k[0],py=((double)y-k[3])*z/k[1];
            double cx=((px*r[0]+py*r[1])+z*r[2])+t[0];
            double cy=((px*r[3]+py*r[4])+z*r[5])+t[1];
            cz=((px*r[6]+py*r[7])+z*r[8])+t[2];
            if(!(cz>0.))continue;
            u=cx*k[4]/cz+k[6];v=cy*k[5]/cz+k[7];
            ix=nearbyint(u);iy=nearbyint(v);value=(float)cz;
            if(fabs(.5-fabs(u-ix))<1e-10||fabs(.5-fabs(v-iy))<1e-10)uncertain=1;
        }
        if(ix>=0. && ix<w && iy>=0. && iy<h){
            size_t at=(size_t)iy*w+(size_t)ix;
            if(value<output[at])output[at]=value;
        }
    }
    for(size_t i=0;i<(size_t)h*w;i++)if(!isfinite(output[i]))output[i]=0.f;
    return uncertain;
}
