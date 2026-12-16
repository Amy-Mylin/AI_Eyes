#pragma once
#include "old_view_recovery.h"
#include "sift_return.h"
#include <condition_variable>
#include <exception>
#include <mutex>
#include <thread>

// 耗时的旧机位检索只读取冻结的帧。跟踪线程始终优先处理当前到帧。
class AsyncRecovery {
    using Sensor = rtabmap::SensorData;
    using Transform = rtabmap::Transform;
    struct Reference { Sensor data; cv::Mat depth; Transform pose; };
    struct Query { Sensor data; cv::Mat depth; std::set<int> mapped; int episode; };
    struct Answer { Sensor data; cv::Mat halfDepth; RecoveryPose match; int episode; std::optional<Sensor> sift; };
    struct Seen {Sensor data;cv::Mat raw,half;};
    OldViewRecovery search_;
    OldViewRecovery verifier_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::deque<Reference> references_;
    std::optional<Query> latest_;
    std::optional<Answer> answer_;
    bool stop_=false;
    std::exception_ptr error_;
    double lastReference_=-1e20, lastQuery_=-1e20;
    Transform lastReferencePose_;
    bool adaptiveKeys_=false,chainReturn_=false;
    int observedEpisode_=-1;
    std::deque<Seen> recent_;
    std::unique_ptr<SiftReturn> siftWorker_,siftCurrent_;
    std::thread worker_;

    static Sensor frozen(const Sensor &input) {
        Sensor copy=input;
        copy.setFeatures(input.keypoints(),input.keypoints3D(),input.descriptors().clone());
        return copy;
    }

    void run() {
        int previousEpisode=-1;
        try {
            for(;;) {
                std::optional<Query> query;
                std::deque<Reference> references;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait(lock,[&]{return stop_ || !references_.empty() || latest_;});
                    if(stop_)return;
                    references.swap(references_);
                    query.swap(latest_);
                }
                for(const auto &reference:references){
                    search_.remember(reference.data,reference.depth,reference.pose);
                    if(siftWorker_){
                        auto s=siftWorker_->observation(reference.data,reference.depth);
                        siftWorker_->geometry.remember(s,reference.depth,reference.pose);
                    }
                }
                if(!query)continue;
                if(query->episode!=previousEpisode){
                    search_.newLossEpisode();if(siftWorker_)siftWorker_->geometry.newLossEpisode();
                }
                previousEpisode=query->episode;
                auto match=search_.find(query->data,query->depth,query->mapped);
                std::optional<Sensor> alternative;
                if(!match && siftWorker_){
                    alternative=siftWorker_->observation(query->data,query->depth);
                    match=siftWorker_->geometry.find(*alternative,query->depth,query->mapped);
                    if(match)match->siftReturn=true;
                }
                if(match) {
                    cv::Mat half;
                    cv::resize(query->depth,half,cv::Size(query->depth.cols/2,query->depth.rows/2),0,0,cv::INTER_NEAREST);
                    std::lock_guard<std::mutex> lock(mutex_);
                    answer_=Answer{std::move(query->data),half,*match,query->episode,std::move(alternative)};
                }
            }
        }catch(...) {
            std::lock_guard<std::mutex> lock(mutex_);
            error_=std::current_exception();
        }
    }

public:
    AsyncRecovery(const rtabmap::CameraModel &camera,const rtabmap::ParametersMap &params)
        :search_(camera,params),verifier_(camera,params),
         adaptiveKeys_(params.count("Wear/AdaptiveKeys")&&params.at("Wear/AdaptiveKeys")=="1"),
         chainReturn_(params.count("Wear/ChainedReturn")&&params.at("Wear/ChainedReturn")=="1") {
        if(params.count("Wear/SiftReturn")&&params.at("Wear/SiftReturn")=="1"){
            siftWorker_=std::make_unique<SiftReturn>(camera,params);siftCurrent_=std::make_unique<SiftReturn>(camera,params);
        }
        worker_=std::thread(&AsyncRecovery::run,this);
    }
    ~AsyncRecovery() {
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;wake_.notify_one();}
        worker_.join();
    }
    void remember(const Sensor &data,const cv::Mat &depth,const Transform &pose) {
        if(!keyViewDue(data.stamp()-lastReference_,lastReferencePose_,pose,.75,adaptiveKeys_) || data.keypoints().size()<80 || data.descriptors().empty())return;
        std::lock_guard<std::mutex> lock(mutex_);
        if(error_)std::rethrow_exception(error_);
        lastReference_=data.stamp();
        lastReferencePose_=pose;
        if(references_.size()>=4)references_.pop_front();
        references_.push_back({frozen(data),depth,pose});
        wake_.notify_one();
    }
    std::optional<RecoveryPose> find(const Sensor &current,const cv::Mat &depth,const std::set<int> &mapped,int episode) {
        if(chainReturn_) {
            if(observedEpisode_!=episode){recent_.clear();observedEpisode_=episode;}
            while(!recent_.empty()&&current.stamp()-recent_.front().data.stamp()>1.35)recent_.pop_front();
            if((recent_.empty()||current.stamp()-recent_.back().data.stamp()>=.10)&&current.keypoints().size()>=50){
                cv::Mat half;cv::resize(depth,half,{depth.cols/2,depth.rows/2},0,0,cv::INTER_NEAREST);
                recent_.push_back({frozen(current),depth,half});
            }
        }
        std::optional<Answer> answer;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if(error_)std::rethrow_exception(error_);
            answer.swap(answer_);
            if(current.stamp()-lastQuery_>=.25 && (siftCurrent_||(current.keypoints().size()>=50 && !current.descriptors().empty()))) {
                lastQuery_=current.stamp();
                latest_=Query{frozen(current),depth,mapped,episode};
                wake_.notify_one();
            }
        }
        if(!answer || answer->episode!=episode || !mapped.count(answer->match.anchor))return {};
        auto direct=verifier_.advance(answer->match,answer->data,answer->halfDepth,current,depth);
        if(!direct && answer->sift && siftCurrent_ && current.stamp()-answer->data.stamp()<=1.0){
            auto now=siftCurrent_->observation(current,depth);
            direct=siftCurrent_->geometry.advance(answer->match,*answer->sift,answer->halfDepth,now,depth);
        }
        if(direct||!chainReturn_||current.stamp()-answer->data.stamp()>1.35)return direct;
        // 两条经不同原帧的实测链都落在同一当前机位，才使用有时延的回接结果。
        std::vector<const Seen*> pivots;
        for(const auto &view:recent_)if(view.data.stamp()>answer->data.stamp()+.07 && view.data.stamp()<current.stamp()-.07)
            pivots.push_back(&view);
        if(pivots.size()<2)return {};
        std::vector<RecoveryPose> possible;
        const size_t first=(pivots.size()-1)/3,last=(2*pivots.size())/3;
        for(const Seen *middle:{pivots[first],pivots[last]}){
            auto firstLeg=verifier_.advance(answer->match,answer->data,answer->halfDepth,middle->data,middle->raw);
            if(!firstLeg)return {};
            auto secondLeg=verifier_.advance(*firstLeg,middle->data,middle->half,current,depth);
            if(!secondLeg)return {};
            possible.push_back(*secondLeg);
        }
        const auto difference=possible[0].pose.inverse()*possible[1].pose;
        const auto angle=std::acos(std::clamp((difference.r11()+difference.r22()+difference.r33()-1.)*.5,-1.,1.));
        if(difference.getNorm()>.07||angle>.055)return {};
        return possible[0].inliers>=possible[1].inliers?possible[0]:possible[1];
    }
};
