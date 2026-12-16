// 失跟时查找已建区域，至少两个旧机位和连续两帧几何核对后才接受回接。
#pragma once
#include <rtabmap/core/Registration.h>
#include <rtabmap/core/RegistrationInfo.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <vector>

struct RecoveryPose {
    int anchor=0;
    rtabmap::Transform pose;
    rtabmap::Transform relative;
    cv::Mat covariance;
    int inliers=0;
    double referenceStamp=0;
    rtabmap::Transform referencePose;
    int transferHops=0;
    bool siftReturn=false;
};

inline bool keyViewDue(double dt,const rtabmap::Transform &last,const rtabmap::Transform &pose,
                       double interval,bool adaptive) {
    if(!adaptive || last.isNull())return dt>=interval;
    if(dt<.19)return false;
    const auto step=last.inverse()*pose;
    const double angle=std::acos(std::clamp((step.r11()+step.r22()+step.r33()-1.)*.5,-1.,1.));
    if(angle>=.22 || step.getNorm()>=.17)return true;
    if(angle>=.09 || step.getNorm()>=.08)return dt>=interval;
    return dt>=std::min(1.05,interval*1.55);
}

class OldViewRecovery {
    struct Reference {
        rtabmap::SensorData data;
        rtabmap::Transform pose;
        cv::Mat depth;
        cv::Mat appearance;
        cv::Mat words;
    };
    struct Pending {
        rtabmap::SensorData data;
        RecoveryPose proposal;
    };
public:
    OldViewRecovery(const rtabmap::CameraModel &camera,rtabmap::ParametersMap parameters,int minInliers=35)
        :camera_(camera),minInliers_(minInliers) {
        multiCue_=parameters["Recovery/MultiCue"]=="1";
        parameters.erase("Recovery/MultiCue");
        guidedConfirm_=parameters["Recovery/GuidedConfirm"]=="1";
        parameters.erase("Recovery/GuidedConfirm");
        adaptiveKeys_=parameters["Wear/AdaptiveKeys"]=="1";
        parameters.erase("Wear/AdaptiveKeys");
        parameters.erase("Wear/ChainedReturn");
        parameters["Vis/CorType"]="0";
        parameters["Vis/CorGuessWinSize"]="0";
        parameters.erase("Wear/SiftReturn");
        parameters["Vis/MinInliers"]=std::to_string(minInliers_);
        parameters["Vis/MinInliersDistribution"]="0.01";
        registration_.reset(rtabmap::Registration::create(parameters));
    }

    void newLossEpisode() {
        pending_.reset();
        lastAttempt_=-1e20;
    }

    // 后台返回的是旧帧的机位。只在当前帧找到新的彩深约束后才允许重启定位。
    std::optional<RecoveryPose> advance(const RecoveryPose &match,const rtabmap::SensorData &old,
                                       const cv::Mat &halfDepth,const rtabmap::SensorData &current,
                                       const cv::Mat &rawDepth) {
        if(current.stamp()<=old.stamp() || current.stamp()-old.stamp()>1.0)return {};
        rtabmap::RegistrationInfo information;
        auto motion=registration_->computeTransformation(old,current,rtabmap::Transform(),&information);
        if(motion.isNull() || information.inliers<minInliers_ || information.covariance.empty() ||
           !cv::checkRange(information.covariance) || !depthAgrees(halfDepth,rawDepth,motion))return {};
        auto result=match;
        result.pose=match.pose*motion;
        result.relative=match.relative*motion;
        // 对跨两次配准的约束采用保守的各向同性上界。
        double adjointBound=1.+std::sqrt(match.relative.x()*match.relative.x()+
                                         match.relative.y()*match.relative.y()+match.relative.z()*match.relative.z());
        double bound=cv::norm(match.covariance,cv::NORM_L2)+
                     adjointBound*adjointBound*cv::norm(information.covariance,cv::NORM_L2);
        if(!std::isfinite(bound) || bound<=0.)return {};
        result.covariance=cv::Mat::eye(6,6,CV_64F)*bound;
        result.inliers=std::min(match.inliers,information.inliers);
        result.transferHops=match.transferHops+1;
        return result;
    }

    void remember(const rtabmap::SensorData &data,const cv::Mat &rawDepth,const rtabmap::Transform &pose) {
        if(!keyViewDue(data.stamp()-lastRemembered_,lastKeyPose_,pose,.75,adaptiveKeys_) || data.keypoints().size()<80 || data.descriptors().empty())return;
        Reference reference;
        reference.data=compactData(data);
        reference.pose=pose;
        cv::resize(rawDepth,reference.depth,cv::Size(rawDepth.cols/2,rawDepth.rows/2),0,0,cv::INTER_NEAREST);
        reference.appearance=appearance(data.imageRaw());
        if(multiCue_)reference.words=descriptorHistogram(data.descriptors());
        references_.push_back(std::move(reference));
        if(references_.size()>240) {
            if(!adaptiveKeys_)references_.pop_front();
            else{
                size_t redundant=1;double least=std::numeric_limits<double>::infinity();
                for(size_t i=1;i+1<references_.size();++i) {
                    const auto relative=references_[i-1].pose.inverse()*references_[i+1].pose;
                    const double angle=std::acos(std::clamp((relative.r11()+relative.r22()+relative.r33()-1.)*.5,-1.,1.));
                    const double separation=relative.getNorm()+.45*angle+.01*(references_[i+1].data.stamp()-references_[i-1].data.stamp());
                    if(separation<least){least=separation;redundant=i;}
                }
                references_.erase(references_.begin()+redundant);
            }
        }
        lastRemembered_=data.stamp();
        lastKeyPose_=pose;
    }

    std::optional<RecoveryPose> find(const rtabmap::SensorData &data,const cv::Mat &rawDepth,
                                   const std::set<int> &mapped) {
        if(data.stamp()-lastAttempt_<.45 || data.keypoints().size()<50 || data.descriptors().empty())return {};
        lastAttempt_=data.stamp();
        // 上一次查询已经由两个不同的旧机位共同定位。之后的小段平移或转头，
        // 同时用「上一查询→当前」与「旧锚点→当前」验证，避免每帧从头检索。
        if(guidedConfirm_ && pending_ && data.stamp()>pending_->data.stamp() &&
           data.stamp()-pending_->data.stamp()<1.8 && mapped.count(pending_->proposal.anchor)) {
            auto anchor=std::find_if(references_.begin(),references_.end(),[&](const Reference &r){return r.data.id()==pending_->proposal.anchor;});
            if(anchor!=references_.end()) {
                rtabmap::RegistrationInfo fromOld,fromLast;
                auto r=registration_->computeTransformation(anchor->data,data,rtabmap::Transform(),&fromOld);
                if(!r.isNull()&&fromOld.inliers>=minInliers_&&!fromOld.covariance.empty()&&cv::checkRange(fromOld.covariance)&&depthAgrees(anchor->depth,rawDepth,r)) {
                    auto motion=registration_->computeTransformation(pending_->data,data,rtabmap::Transform(),&fromLast);
                    if(!motion.isNull()&&fromLast.inliers>=minInliers_&&closePose(anchor->pose*r,pending_->proposal.pose*motion)) {
                        pending_.reset();
                        return RecoveryPose{anchor->data.id(),anchor->pose*r,r,fromOld.covariance.clone(),fromOld.inliers,anchor->data.stamp(),anchor->pose};
                    }
                }
            }
        }
        cv::Mat query=appearance(data.imageRaw());
        if(query.empty())return {};
        std::vector<std::pair<double,size_t>> ranked;
        std::vector<std::pair<double,size_t>> descriptorRanks;
        const auto histogram=multiCue_?descriptorHistogram(data.descriptors()):cv::Mat();
        for(size_t index=0;index<references_.size();++index) {
            const auto &reference=references_[index];
            if(!reference.appearance.empty() && mapped.count(reference.data.id())) {
                ranked.emplace_back(cv::norm(query,reference.appearance),index);
                if(!histogram.empty() && !reference.words.empty())
                    descriptorRanks.emplace_back(-histogram.dot(reference.words),index);
            }
        }
        std::sort(ranked.begin(),ranked.end());
        std::vector<size_t> choices;
        if(!multiCue_) {
            for(size_t i=0;i<std::min<size_t>(8,ranked.size());++i)choices.push_back(ranked[i].second);
        } else {
            std::sort(descriptorRanks.begin(),descriptorRanks.end());
            for(size_t i=0;i<std::min<size_t>(8,ranked.size());++i)choices.push_back(ranked[i].second);
            auto add=[&](size_t id) {
                if(std::find(choices.begin(),choices.end(),id)!=choices.end())return;
                // 避免十个候选全来自同一次停留；保留跨时间、方向或位置的锚点。
                for(auto used:choices)if(std::abs(references_[used].data.stamp()-references_[id].data.stamp())<2. &&
                       closePose(references_[used].pose,references_[id].pose))return;
                choices.push_back(id);
            };
            for(size_t i=0;i<ranked.size() && choices.size()<16;++i) {
                if(i<descriptorRanks.size())add(descriptorRanks[i].second);
                if(choices.size()<16)add(ranked[i].second);
            }
        }
        std::vector<RecoveryPose> proposals;
        for(auto index:choices) {
            const auto &reference=references_[index];
            rtabmap::RegistrationInfo information;
            auto relative=registration_->computeTransformation(reference.data,data,rtabmap::Transform(),&information);
            if(relative.isNull() || information.inliers<minInliers_ || information.covariance.empty() ||
               !cv::checkRange(information.covariance))continue;
            if(!depthAgrees(reference.depth,rawDepth,relative))continue;
            proposals.push_back({reference.data.id(),reference.pose*relative,relative,
                                 information.covariance.clone(),information.inliers,
                                 reference.data.stamp(),reference.pose});
        }
        std::optional<RecoveryPose> selected;
        for(size_t a=0;a<proposals.size();++a) {
            for(size_t b=a+1;b<proposals.size();++b) {
                if(std::abs(proposals[a].referenceStamp-proposals[b].referenceStamp)>1.5 &&
                   !closePose(proposals[a].referencePose,proposals[b].referencePose) &&
                   closePose(proposals[a].pose,proposals[b].pose)) {
                    auto better=proposals[a].inliers>=proposals[b].inliers?proposals[a]:proposals[b];
                    if(!selected || better.inliers>selected->inliers)selected=better;
                }
            }
        }
        if(!selected)return {};
        if(pending_ && data.stamp()-pending_->data.stamp()<1.8) {
            rtabmap::RegistrationInfo information;
            auto motion=registration_->computeTransformation(pending_->data,data,rtabmap::Transform(),&information);
            if(!motion.isNull() && information.inliers>=minInliers_ &&
               closePose(pending_->proposal.pose*motion,selected->pose)) {
                pending_.reset();
                return selected;
            }
        }
        pending_=Pending{compactData(data),*selected};
        return {};
    }

private:
    static cv::Mat descriptorHistogram(const cv::Mat &descriptors) {
        if(descriptors.type()!=CV_8UC1 || descriptors.cols!=32 || descriptors.empty())return {};
        cv::Mat counts=cv::Mat::zeros(1,8*256,CV_32F);
        float *values=counts.ptr<float>();
        for(int row=0;row<descriptors.rows;++row) {
            const auto *bytes=descriptors.ptr<uint8_t>(row);
            for(int group=0;group<8;++group) {
                unsigned int word=0;
                for(int bit=0;bit<8;++bit) {
                    int address=(group*31+bit*29)%256;
                    word|=static_cast<unsigned int>((bytes[address/8]>>(address%8))&1)<<bit;
                }
                values[group*256+word]+=1;
            }
        }
        cv::sqrt(counts,counts);
        cv::normalize(counts,counts);
        return counts;
    }

    static cv::Mat appearance(const cv::Mat &image) {
        cv::Mat gray,small;
        if(image.channels()==3)cv::cvtColor(image,gray,cv::COLOR_BGR2GRAY);
        else gray=image;
        cv::resize(gray,small,cv::Size(32,24),0,0,cv::INTER_AREA);
        small.convertTo(small,CV_32F);
        cv::Scalar mean,deviation;
        cv::meanStdDev(small,mean,deviation);
        if(deviation[0]<5)return {};
        return (small-mean[0])/deviation[0];
    }

    rtabmap::SensorData compactData(const rtabmap::SensorData &data) const {
        cv::Mat gray;
        if(data.imageRaw().channels()==3)cv::cvtColor(data.imageRaw(),gray,cv::COLOR_BGR2GRAY);
        else gray=data.imageRaw().clone();
        rtabmap::SensorData snapshot(gray,cv::Mat(),camera_,data.id(),data.stamp());
        snapshot.setFeatures(data.keypoints(),data.keypoints3D(),data.descriptors().clone());
        return snapshot;
    }

    static bool closePose(const rtabmap::Transform &a,const rtabmap::Transform &b) {
        auto delta=a.inverse()*b;
        double distance=std::sqrt(delta.x()*delta.x()+delta.y()*delta.y()+delta.z()*delta.z());
        double cosine=std::clamp((delta(0,0)+delta(1,1)+delta(2,2)-1.)*.5,-1.,1.);
        return distance<.15 && std::acos(cosine)<.14;
    }

    bool depthAgrees(const cv::Mat &referenceDepth,const cv::Mat &current,const rtabmap::Transform &relative) const {
        auto optical=camera_.localTransform().inverse()*relative*camera_.localTransform();
        int common=0,agreed=0;
        double squaredError=0;
        for(int y=0;y<current.rows;y+=8) {
            for(int x=0;x<current.cols;x+=8) {
                float z=current.at<float>(y,x);
                if(!std::isfinite(z) || z<.25f || z>6.f)continue;
                float px=(x-camera_.cx())*z/camera_.fx();
                float py=(y-camera_.cy())*z/camera_.fy();
                float tx=optical(0,0)*px+optical(0,1)*py+optical(0,2)*z+optical(0,3);
                float ty=optical(1,0)*px+optical(1,1)*py+optical(1,2)*z+optical(1,3);
                float tz=optical(2,0)*px+optical(2,1)*py+optical(2,2)*z+optical(2,3);
                if(tz<.25f)continue;
                int u=std::lround((tx*camera_.fx()/tz+camera_.cx())*.5);
                int v=std::lround((ty*camera_.fy()/tz+camera_.cy())*.5);
                if(u<0 || v<0 || u>=referenceDepth.cols || v>=referenceDepth.rows)continue;
                float measured=referenceDepth.at<float>(v,u);
                if(!std::isfinite(measured) || measured<.25f || measured>6.f)continue;
                ++common;
                double error=std::abs(tz-measured);
                if(error<.045+.025*measured){++agreed;squaredError+=error*error;}
            }
        }
        return common>=150 && agreed>=common*.70 && std::sqrt(squaredError/std::max(1,agreed))<.09;
    }

    rtabmap::CameraModel camera_;
    std::unique_ptr<rtabmap::Registration> registration_;
    std::deque<Reference> references_;
    std::optional<Pending> pending_;
    double lastRemembered_=-1e20,lastAttempt_=-1e20;
    bool multiCue_=false;
    bool adaptiveKeys_=false;
    rtabmap::Transform lastKeyPose_;
    bool guidedConfirm_=false;
    int minInliers_;
};
