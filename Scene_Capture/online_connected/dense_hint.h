#pragma once
#include <opencv2/rgbd.hpp>
#include <opencv2/imgproc.hpp>
#include <rtabmap/core/CameraModel.h>
#include <cmath>

// 稠密配准只用于提出相邻帧的运动猜测，最终机位仍由RTAB-Map视觉几何确认。
class DenseHint {
    struct SmallFrame {cv::Mat grey,depth;double stamp=0.;};
    rtabmap::CameraModel camera_;
    cv::Ptr<cv::rgbd::RgbdICPOdometry> solver_;
    SmallFrame previous_,current_;
    cv::Mat K_;
    SmallFrame prepare(const cv::Mat &color,const cv::Mat &raw,double stamp) {
        cv::Size size(raw.cols/2,raw.rows/2);
        cv::Mat small,grey,depth(size,CV_32FC1);
        cv::resize(color,small,size,0,0,cv::INTER_AREA);
        if(small.channels()==3)cv::cvtColor(small,grey,cv::COLOR_BGR2GRAY);else grey=small;
        for(int y=0;y<size.height;++y)for(int x=0;x<size.width;++x){
            float low=8,high=0,sum=0;int count=0;
            for(int j=0;j<2;++j)for(int i=0;i<2;++i){
                float z=raw.at<float>(2*y+j,2*x+i);
                if(std::isfinite(z)&&z>.25&&z<6){low=std::min(low,z);high=std::max(high,z);sum+=z;++count;}
            }
            depth.at<float>(y,x)=count>=2 && high-low<.05+.02*low?sum/count:std::numeric_limits<float>::quiet_NaN();
        }
        return {grey,depth,stamp};
    }
public:
    explicit DenseHint(const rtabmap::CameraModel &camera):camera_(camera) {
        K_=(cv::Mat_<float>(3,3)<<camera.fx()/2,0,(camera.cx()+.5)/2-.5,0,camera.fy()/2,(camera.cy()+.5)/2-.5,0,0,1);
        solver_=cv::rgbd::RgbdICPOdometry::create(K_,.25,6.,.12,.15,std::vector<int>{5,5,6},std::vector<float>{7,4,2});
    }
    rtabmap::Transform prediction(const cv::Mat &color,const cv::Mat &raw,double stamp) {
        using rtabmap::Transform;
        current_=prepare(color,raw,stamp);
        double dt=stamp-previous_.stamp;
        if(previous_.grey.empty() || dt<=0 || dt>.35)return {};
        cv::Mat result;
        bool ok=solver_->compute(previous_.grey,previous_.depth,cv::Mat(),current_.grey,current_.depth,cv::Mat(),result);
        if(!ok || result.rows!=4 || !cv::checkRange(result))return {};
        result.convertTo(result,CV_64F);
        auto T=Transform(result.at<double>(0,0),result.at<double>(0,1),result.at<double>(0,2),result.at<double>(0,3),
                         result.at<double>(1,0),result.at<double>(1,1),result.at<double>(1,2),result.at<double>(1,3),
                         result.at<double>(2,0),result.at<double>(2,1),result.at<double>(2,2),result.at<double>(2,3));
        double angle=std::acos(std::clamp((T.r11()+T.r22()+T.r33()-1.)*.5,-1.,1.));
        if(T.getNorm()>.05+2.5*dt || angle>.08+5.*dt || (angle<.008 && T.getNorm()<.008))return {};
        return camera_.localTransform()*T.inverse()*camera_.localTransform().inverse();
    }
    void accept(){previous_=current_;}
};
