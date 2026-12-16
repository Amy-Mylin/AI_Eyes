#pragma once
#include "old_view_recovery.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/video/tracking.hpp>
#include <array>

// 视觉描述子在走动抖动时可能失配。用两个近邻已知机位各自解当前六自由度，
// 只有光流往返、图像分布及两侧原始深度同时通过，才提交短时恢复。
class ShortMotion {
    using Transform=rtabmap::Transform;
    struct Reference {
        int id;
        double stamp;
        Transform pose;
        cv::Mat gray,depth;
        std::vector<cv::Point2f> xy;
    };
    rtabmap::CameraModel camera_;
    cv::Mat intrinsics_;
    std::deque<Reference> history_;
    double lastTry_=-1e20;

    static float depthAt(const cv::Mat &depth,const cv::Point2f &p) {
        int x=cvRound(p.x),y=cvRound(p.y);
        if(x<1||y<1||x+1>=depth.cols||y+1>=depth.rows)return 0;
        std::array<float,9> values;
        size_t n=0;
        for(int j=-1;j<=1;++j)for(int i=-1;i<=1;++i) {
            float z=depth.at<float>(y+j,x+i);
            if(std::isfinite(z)&&z>.25f&&z<6.f)values[n++]=z;
        }
        if(n<3)return 0;
        std::sort(values.begin(),values.begin()+n);
        if(values[n-1]-values[0]>.05f+.015f*values[n/2])return 0;
        return values[n/2];
    }

    std::optional<RecoveryPose> fit(const Reference &reference,const cv::Mat &gray,const cv::Mat &raw,double interval) const {
        if(reference.xy.size()<32)return {};
        std::vector<uchar> forwardOK,backOK;
        std::vector<cv::Point2f> forward,back;
        std::vector<float> errors;
        cv::Size window(21,21);
        cv::TermCriteria criteria(cv::TermCriteria::COUNT|cv::TermCriteria::EPS,18,.03);
        cv::calcOpticalFlowPyrLK(reference.gray,gray,reference.xy,forward,forwardOK,errors,window,3,criteria);
        cv::calcOpticalFlowPyrLK(gray,reference.gray,forward,back,backOK,errors,window,3,criteria);
        std::vector<cv::Point3f> points;
        std::vector<cv::Point2f> pixels;
        std::vector<float> depths;
        for(size_t i=0;i<forward.size();++i) {
            if(!forwardOK[i]||!backOK[i]||cv::norm(reference.xy[i]-back[i])>1.0)continue;
            float z=depthAt(reference.depth,reference.xy[i]),target=depthAt(raw,forward[i]);
            if(!z||!target)continue;
            points.emplace_back((reference.xy[i].x-camera_.cx())*z/camera_.fx(),(reference.xy[i].y-camera_.cy())*z/camera_.fy(),z);
            pixels.push_back(forward[i]);depths.push_back(target);
        }
        if(points.size()<35)return {};
        cv::Mat rv,tv,inliers;
        if(!cv::solvePnPRansac(points,pixels,intrinsics_,cv::Mat(),rv,tv,false,100,2.,.995,inliers,cv::SOLVEPNP_EPNP)||
           inliers.rows<35||inliers.rows<.65*points.size())return {};
        cv::Mat R;
        cv::Rodrigues(rv,R);
        std::array<bool,12> occupied{};
        int agreement=0;
        std::vector<double> residuals;
        for(int k=0;k<inliers.rows;++k) {
            int i=inliers.at<int>(k);
            auto p=points[i];
            double z=R.at<double>(2,0)*p.x+R.at<double>(2,1)*p.y+R.at<double>(2,2)*p.z+tv.at<double>(2);
            double error=std::abs(z-depths[i]);
            if(error>.04+.018*z)continue;
            ++agreement; residuals.push_back(error);
            int x=std::clamp(int(pixels[i].x*4/gray.cols),0,3);
            int y=std::clamp(int(pixels[i].y*3/gray.rows),0,2);
            occupied[y*4+x]=true;
        }
        if(agreement<35||agreement<.8*inliers.rows||std::count(occupied.begin(),occupied.end(),true)<5)return {};
        if(cv::norm(tv)>.07+2.5*interval || cv::norm(rv)>.12+4*interval)return {};
        Transform currentFromPrevious(R.at<double>(0,0),R.at<double>(0,1),R.at<double>(0,2),tv.at<double>(0),
                                      R.at<double>(1,0),R.at<double>(1,1),R.at<double>(1,2),tv.at<double>(1),
                                      R.at<double>(2,0),R.at<double>(2,1),R.at<double>(2,2),tv.at<double>(2));
        Transform relative=camera_.localTransform()*currentFromPrevious.inverse()*camera_.localTransform().inverse();
        std::sort(residuals.begin(),residuals.end());
        double sigma=.035+residuals[residuals.size()/2];
        return RecoveryPose{reference.id,reference.pose*relative,relative,cv::Mat::eye(6,6,CV_64F)*(sigma*sigma),
                            agreement,reference.stamp,reference.pose};
    }
public:
    explicit ShortMotion(const rtabmap::CameraModel &camera):camera_(camera) {
        intrinsics_=(cv::Mat_<double>(3,3)<<camera.fx(),0.,camera.cx(),0.,camera.fy(),camera.cy(),0.,0.,1.);
    }
    void remember(const rtabmap::SensorData &data,const cv::Mat &depth,const Transform &pose,double minimumInterval=.10) {
        if(!history_.empty()&&data.stamp()-history_.back().stamp<minimumInterval)return;
        cv::Mat gray;
        if(data.imageRaw().channels()==3)cv::cvtColor(data.imageRaw(),gray,cv::COLOR_BGR2GRAY);
        else gray=data.imageRaw();
        Reference reference{data.id(),data.stamp(),pose,gray,depth,{}};
        cv::goodFeaturesToTrack(gray,reference.xy,380,.006,6);
        history_.push_back(std::move(reference));
        while(history_.size()>5)history_.pop_front();
    }
    Transform prior(const rtabmap::SensorData &data,const cv::Mat &raw,const Transform &lastTrusted) const {
        if(history_.empty()||lastTrusted.isNull())return {};
        const auto &ref=history_.back();double dt=data.stamp()-ref.stamp;
        if(dt<=0 || dt>.42)return {};
        cv::Mat grey;
        if(data.imageRaw().channels()==3)cv::cvtColor(data.imageRaw(),grey,cv::COLOR_BGR2GRAY);
        else grey=data.imageRaw();
        auto observation=fit(ref,grey,raw,dt);
        return observation?lastTrusted.inverse()*observation->pose:Transform();
    }
    std::optional<RecoveryPose> estimate(const rtabmap::SensorData &data,const cv::Mat &depth,int &second) {
        if(history_.size()<2 || data.stamp()-history_.back().stamp>.65 || data.stamp()-lastTry_<.08)return {};
        lastTry_=data.stamp();
        cv::Mat gray;
        if(data.imageRaw().channels()==3)cv::cvtColor(data.imageRaw(),gray,cv::COLOR_BGR2GRAY);
        else gray=data.imageRaw();
        std::optional<RecoveryPose> first;
        for(auto it=history_.rbegin();it!=history_.rend();++it) {
            double dt=data.stamp()-it->stamp;
            if(dt<=0 || dt>.65)continue;
            auto vote=fit(*it,gray,depth,dt);
            if(!vote)continue;
            if(!first){first=vote;continue;}
            auto difference=first->pose.inverse()*vote->pose;
            const double cosine=std::clamp((difference.r11()+difference.r22()+difference.r33()-1.)*.5,-1.,1.);
            if(difference.getNorm()<.06 && std::acos(cosine)<.06) {
                second=vote->anchor;
                return first;
            }
        }
        return {};
    }
    void clear(){history_.clear();}
};
