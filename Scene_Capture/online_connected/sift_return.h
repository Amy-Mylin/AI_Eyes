#pragma once
#include "old_view_recovery.h"
#include <rtabmap/core/Features2d.h>
#include <opencv2/features2d.hpp>

// 仅用于旧视角复认。以当帧真实深度反投影，用不同旧机位和随后当前帧再次核验。
class SiftReturn {
    rtabmap::CameraModel camera_;
    cv::Ptr<cv::SIFT> detector_=cv::SIFT::create(700,3,.014,12,1.3);
    cv::Ptr<cv::CLAHE> contrast_=cv::createCLAHE(2.,{6,4});
    std::unique_ptr<rtabmap::Feature2D> projector_;
    static rtabmap::ParametersMap settings(rtabmap::ParametersMap p){
        p["Vis/FeatureType"]="1";p["Vis/CorNNType"]="1";p["Vis/CorNNDR"]="0.80";
        p["Vis/EstimationType"]="1";p["Vis/MinInliersDistribution"]="0.015";
        p["Recovery/MultiCue"]="1";p["Recovery/GuidedConfirm"]="1";
        return p;
    }
public:
    OldViewRecovery geometry;
    SiftReturn(const rtabmap::CameraModel &c,const rtabmap::ParametersMap &p):camera_(c),
        projector_(rtabmap::Feature2D::create(rtabmap::Feature2D::kFeatureSift,settings(p))),geometry(c,settings(p),28) {}
    rtabmap::SensorData observation(const rtabmap::SensorData &source,const cv::Mat &raw){
        cv::Mat grey,enhanced;
        if(source.imageRaw().channels()==3)cv::cvtColor(source.imageRaw(),grey,cv::COLOR_BGR2GRAY);else grey=source.imageRaw();
        contrast_->apply(grey,enhanced);
        std::vector<cv::KeyPoint> points;cv::Mat desc;
        detector_->detectAndCompute(enhanced,cv::noArray(),points,desc);
        for(int r=0;r<desc.rows;++r){auto row=desc.row(r);cv::normalize(row,row,1.,0.,cv::NORM_L1);}
        if(!desc.empty())cv::sqrt(desc,desc);
        rtabmap::SensorData result(grey,raw,camera_,source.id(),source.stamp());
        if(!points.empty())result.setFeatures(points,projector_->generateKeypoints3D(result,points),desc);
        return result;
    }
};
