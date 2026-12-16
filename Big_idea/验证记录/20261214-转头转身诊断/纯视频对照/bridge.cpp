// 只衔接两幅灰度图和相机参数。失败时不能使用库中保留的上一帧变换。
#include "viso_stereo.h"
#include <cstdlib>
using VO=VisualOdometryStereo;
extern "C" {
__declspec(dllexport) VO* start_stereo(double f,double u,double v,double base){
    VO::parameters p;
    p.calib.f=f; p.calib.cu=u; p.calib.cv=v; p.base=base;
    std::srand(7);
    return new VO(p);
}
__declspec(dllexport) int step_stereo(VO* vo, unsigned char* left, unsigned char* right,double* out){
    int32_t dims[3]={640,480,640};
    if(!vo->process(left,right,dims)) return 0;
    Matrix m=vo->getMotion();
    for(int i=0;i<4;i++) for(int j=0;j<4;j++) out[4*i+j]=m.val[i][j];
    return vo->getNumberOfInliers();
}
__declspec(dllexport) void stop_stereo(VO* vo){delete vo;}
}
