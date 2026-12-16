#pragma once
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/SensorData.h>
#include <opencv2/imgproc.hpp>
#include <Eigen/Core>
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <mutex>
#include <thread>
#include <vector>

// 丢失房间坐标时仍保留眼前环境，局部机位始终带独立编号，禁止直接加入主地图。
class LocalSegments {
    using Transform=rtabmap::Transform;
    using Sensor=rtabmap::SensorData;
    struct Job {
        int group,id;
        double stamp;
        cv::Mat color,depth,raw;
        bool primary;
        const char *stage;
    };
    struct SamplePoint {float x,y,z;unsigned char r,g,b;};
    std::filesystem::path out_;
    rtabmap::CameraModel camera_;
    rtabmap::ParametersMap config_;
    std::deque<Job> prefix_,early_,work_;
    std::mutex mutex_;
    std::condition_variable wake_;
    std::exception_ptr failure_;
    bool stop_=false,active_=false;
    int group_=0;
    double lastPrefix_=-1e20,lastQueued_=-1e20,resumed_=0;
    size_t dropped_=0;
    std::thread worker_;

    void enqueue(Job job) {
        job.group=group_;
        std::lock_guard<std::mutex> lock(mutex_);
        if(failure_)std::rethrow_exception(failure_);
        if(work_.size()>=28){work_.pop_front();++dropped_;}
        work_.push_back(std::move(job));wake_.notify_one();
    }
    static void matrixJson(std::ostream &stream,const Transform &pose) {
        if(pose.isNull()){stream<<"null";return;}
        stream<<'[';
        for(int r=0;r<4;++r)for(int c=0;c<4;++c){
            if(r||c)stream<<',';
            stream<<(r==3?(c==3?1.:0.):pose(r,c));
        }
        stream<<']';
    }
    void addPoints(std::vector<SamplePoint> &points,const Job &job,const Transform &optical) {
        auto transform=optical.toEigen4f();
        for(int y=3;y<job.raw.rows;y+=10)for(int x=3;x<job.raw.cols;x+=10) {
            float z=job.raw.at<float>(y,x);
            if(!(z>.25f && z<6.f))continue;
            Eigen::Vector4f local((x-camera_.cx())*z/camera_.fx(),(y-camera_.cy())*z/camera_.fy(),z,1.f);
            auto p=(transform*local).eval();
            auto bgr=job.color.at<cv::Vec3b>(y,x);
            points.push_back({p.x(),p.y(),p.z(),bgr[2],bgr[1],bgr[0]});
        }
        if(points.size()>85000){
            size_t kept=0;
            for(size_t i=0;i<points.size();i+=2)points[kept++]=points[i];
            points.resize(kept);
        }
    }
    void publish(const std::vector<SamplePoint> &points,int group,int section,int revision,int frame) {
        if(points.empty())return;
        auto name="local-"+std::to_string(group)+"-"+std::to_string(section)+".ply";
        auto temp=out_/(name+".partial");
        std::ofstream file(temp,std::ios::binary);
        file<<"ply\nformat binary_little_endian 1.0\nelement vertex "<<points.size()
            <<"\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
        std::vector<char> packed(points.size()*15);
        for(size_t i=0;i<points.size();++i) {
            const float coords[]={points[i].x,points[i].y,points[i].z};
            const unsigned char rgb[]={points[i].r,points[i].g,points[i].b};
            std::memcpy(packed.data()+i*15,coords,12);std::memcpy(packed.data()+i*15+12,rgb,3);
        }
        file.write(packed.data(),packed.size());file.close();
        if(!file)throw std::runtime_error("local observation write failed");
        std::filesystem::rename(temp,out_/name);
        std::ofstream state(out_/"local-current.json.partial");
        state<<"{\"group\":"<<group<<",\"section\":"<<section<<",\"revision\":"<<revision
             <<",\"frame\":"<<frame<<",\"points\":"<<points.size()<<",\"asset\":\""<<name
             <<"\",\"coordinate\":\"local_only\",\"first_camera\":";
        matrixJson(state,camera_.localTransform());state<<'}';state.close();
        std::filesystem::rename(out_/"local-current.json.partial",out_/"local-current.json");
    }

    void run(){
        try {
            std::ofstream trace(out_/"local-tracking.jsonl");
            trace<<std::setprecision(17);
            std::unique_ptr<rtabmap::Odometry> odom;
            std::vector<SamplePoint> points;
            int group=-1,section=0,revision=0,lastFrame=0;
            double lastValid=-1e20,lastCloud=-1e20;
            bool initialized=false;
            for(;;) {
                Job job;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    wake_.wait(lock,[&]{return stop_||!work_.empty();});
                    if(stop_&&work_.empty())break;
                    job=std::move(work_.front());work_.pop_front();
                }
                if(group!=job.group || (initialized&&job.stamp-lastValid>.95)){
                    publish(points,group,section,++revision,lastFrame);
                    section=group!=job.group?1:section+1;group=job.group;
                    points.clear();lastCloud=-1e20;initialized=false;
                    odom.reset(rtabmap::Odometry::create(config_));
                }
                Sensor current(job.color,job.depth,camera_,job.id,job.stamp);
                rtabmap::OdometryInfo info;
                auto pose=odom->process(current,&info);
                if(!initialized&&!pose.isNull()&&info.features<100){odom->reset();pose=Transform();}
                bool observed=!pose.isNull()&&(info.reg.inliers>=20 || !initialized);
                Transform optical;
                if(observed){
                    initialized=true;lastValid=job.stamp;lastFrame=job.id;optical=pose*camera_.localTransform();
                    if(job.stamp-lastCloud>=.6) {
                        addPoints(points,job,optical);lastCloud=job.stamp;
                        publish(points,group,section,++revision,job.id);
                    }
                }
                trace<<"{\"frame\":"<<job.id<<",\"stamp_s\":"<<job.stamp<<",\"group\":"<<group<<",\"section\":"<<section
                     <<",\"stage\":\""<<job.stage<<"\",\"global_valid\":"<<(job.primary?"true":"false")
                     <<",\"local_inliers\":"<<info.reg.inliers<<",\"features\":"<<info.features<<",\"local_pose\":";
                matrixJson(trace,optical);trace<<"}"<<std::endl;
            }
            publish(points,group,section,++revision,lastFrame);
            std::ofstream(out_/"local-queue.json")<<"{\"queue_dropped\":"<<dropped_<<"}";
        }catch(...) {
            std::lock_guard<std::mutex> lock(mutex_);failure_=std::current_exception();
        }
    }
public:
    LocalSegments(std::filesystem::path out,const rtabmap::CameraModel &camera,rtabmap::ParametersMap config)
        :out_(out),camera_(camera),config_(std::move(config)) {
        config_["Vis/MaxFeatures"]="900";config_["OdomF2M/MaxSize"]="1900";
        config_["OdomF2M/BundleAdjustment"]="0";config_["Odom/ResetCountdown"]="0";
        worker_=std::thread(&LocalSegments::run,this);
    }
    ~LocalSegments(){close();}
    void close(){
        {std::lock_guard<std::mutex> lock(mutex_);stop_=true;wake_.notify_one();}
        if(worker_.joinable())worker_.join();
    }
    void check(){std::lock_guard<std::mutex> lock(mutex_);if(failure_)std::rethrow_exception(failure_);}
    void observe(const Sensor &data,const cv::Mat &color,const cv::Mat &depth,const cv::Mat &raw,
                 bool trusted){
        double stamp=data.stamp();
        Job job{group_,data.id(),stamp,color,depth,raw,trusted,trusted?"return":"lost"};
        if(!active_){
            if(trusted){
                early_.clear();
                if(stamp-lastPrefix_>=.12){job.stage="before";prefix_.push_back(job);lastPrefix_=stamp;}
                while(prefix_.size()>13)prefix_.pop_front();
                return;
            }
            early_.push_back(job);
            while(early_.size()>12)early_.pop_front();
            if(early_.size()<3 || stamp-early_.front().stamp<.18)return;
            ++group_;active_=true;resumed_=0;
            for(auto reference:prefix_)enqueue(std::move(reference));
            for(auto lost:early_)enqueue(std::move(lost));
            prefix_.clear();early_.clear();lastQueued_=stamp;
            return;
        }
        if(stamp-lastQueued_>=.069){enqueue(job);lastQueued_=stamp;}
        if(trusted){
            if(!resumed_)resumed_=stamp;
            if(stamp-resumed_>=2.5){active_=false;resumed_=0;lastPrefix_=-1e20;}
        }else resumed_=0;
    }
};
