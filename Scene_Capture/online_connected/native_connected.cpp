// 连续位姿在主线程计算，回环和点云发布在独立线程运行。
#include <rtabmap/core/Odometry.h>
#include <rtabmap/core/OdometryInfo.h>
#include <rtabmap/core/Rtabmap.h>
#include <rtabmap/core/CameraModel.h>
#include <rtabmap/core/SensorData.h>
#include <rtabmap/core/Link.h>
#include <rtabmap/utilite/ULogger.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/common/transforms.h>
#include <pcl/common/point_tests.h>
#include <opencv2/imgproc.hpp>
#include <atomic>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>
#include "old_view_recovery.h"
#include "async_recovery.h"
#include "short_motion.h"
#include "dense_hint.h"
#include "local_segments.h"

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Point = pcl::PointXYZRGB;
using Cloud = pcl::PointCloud<Point>;
using namespace rtabmap;

double wallSeconds() {
    return std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
}

void writeMatrix(std::ostream &stream, const Transform &pose) {
    stream << '[';
    for (int row=0; row<4; ++row) {
        for (int col=0; col<4; ++col) {
            if (row || col) stream << ',';
            stream << (row==3 ? (col==3 ? 1.0 : 0.0) : pose(row,col));
        }
    }
    stream << ']';
}

struct Header {
    uint32_t magic, width, height, frame;
    double stamp, captureWall, scheduledMono;
};
static_assert(sizeof(Header)==40);

struct MappingJob {
    SensorData data;
    cv::Mat rawDepth;
    Transform pose;
    cv::Mat covariance;
    Header header;
    cv::Mat color;
    int recoveryAnchor=0;
    Transform recoveryTransform;
    cv::Mat recoveryCovariance;
};

class Mapper {
public:
    Mapper(const fs::path &output, const CameraModel &camera, ParametersMap parameters)
        : output_(output), camera_(camera) {
        chunkPreview_=parameters["Wear/ChunkPreview"]=="1";
        parameters.erase("Wear/ChunkPreview");
        adaptiveKeys_=parameters["Wear/AdaptiveKeys"]=="1";
        parameters.erase("Wear/AdaptiveKeys");parameters.erase("Wear/ChainedReturn");
        parameters["Mem/GenerateIds"]="false";
        parameters["Vis/CorType"]="0";
        parameters["RGBD/LinearUpdate"]="0";
        parameters["RGBD/AngularUpdate"]="0";
        parameters["Rtabmap/DetectionRate"]="0";
        map_.init(parameters, (output_/"scene.db").string());
        worker_=std::thread(&Mapper::run, this);
    }

    bool submit(MappingJob job) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failed_) throw std::runtime_error("mapping worker failed; see mapping-error.txt");
        if (!keyViewDue(job.header.stamp-lastQueued_,lastQueuedPose_,job.pose,.45,adaptiveKeys_) && !job.recoveryAnchor) return false;
        if (pending_ && pending_->recoveryAnchor && !job.recoveryAnchor) return false;
        if (pending_) ++replaced_;
        lastQueued_=job.header.stamp;
        lastQueuedPose_=job.pose;
        pending_=std::make_unique<MappingJob>(std::move(job));
        condition_.notify_one();
        return true;
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopped_=true;
            condition_.notify_one();
        }
        if (worker_.joinable()) worker_.join();
    }
    ~Mapper() { close(); }

    std::set<int> knownNodes() {
        std::lock_guard<std::mutex> lock(mutex_);
        return knownNodes_;
    }

private:
    Cloud::Ptr localCloud(const MappingJob &job) {
        auto cloud=Cloud::Ptr(new Cloud);
        const cv::Mat &color=job.color;
        for (int y=0; y<job.rawDepth.rows; y+=4) {
            for (int x=0; x<job.rawDepth.cols; x+=4) {
                float z=job.rawDepth.at<float>(y,x);
                if (!std::isfinite(z) || z<.25f || z>6.f) continue;
                Point point;
                point.x=(x-camera_.cx())*z/camera_.fx();
                point.y=(y-camera_.cy())*z/camera_.fy();
                point.z=z;
                cv::Vec3b pixel=color.at<cv::Vec3b>(y,x);
                point.r=pixel[2]; point.g=pixel[1]; point.b=pixel[0];
                cloud->push_back(point);
            }
        }
        // 先规约每个机位的重复表面，减少每次回环后全场景重投影的负担。
        Cloud::Ptr reduced(new Cloud);
        pcl::VoxelGrid<Point> filter;
        filter.setInputCloud(cloud);
        filter.setLeafSize(.04f,.04f,.04f);
        filter.filter(*reduced);
        return reduced;
    }

    Cloud mergedSurface(const std::map<int,Transform> &poses) {
        Cloud::Ptr merged(new Cloud);
        for (const auto &[id,pose]:poses) {
            auto found=clouds_.find(id);
            if (found==clouds_.end()) continue;
            Cloud transformed;
            pcl::transformPointCloud(*found->second,transformed,(pose*camera_.localTransform()).toEigen4f());
            *merged+=transformed;
        }
        pcl::VoxelGrid<Point> filter;
        filter.setInputCloud(merged);
        filter.setLeafSize(.04f,.04f,.04f);
        Cloud surface;
        filter.filter(surface);
        return surface;
    }

    size_t writeCloud(const Cloud &surface,const std::string &name,size_t limit) {
        auto temporary=output_/(name+".partial");
        std::ofstream asset(temporary,std::ios::binary);
        size_t step=std::max<size_t>(1,(surface.size()+limit-1)/limit);
        size_t count=(surface.size()+step-1)/step;
        asset << "ply\nformat binary_little_endian 1.0\nelement vertex " << count
              << "\nproperty float x\nproperty float y\nproperty float z\nproperty uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
        std::vector<char> packed(count*15);
        size_t offset=0;
        for (size_t index=0; index<surface.size(); index+=step) {
            const auto &point=surface[index];
            const float xyz[]={point.x,point.y,point.z};
            const uint8_t rgb[]={point.r,point.g,point.b};
            std::memcpy(packed.data()+offset,xyz,sizeof(xyz));
            std::memcpy(packed.data()+offset+sizeof(xyz),rgb,sizeof(rgb));
            offset+=15;
        }
        asset.write(packed.data(),packed.size());
        asset.close();
        if (!asset) throw std::runtime_error("point-cloud write failed");
        fs::rename(temporary,output_/name);
        return count;
    }

    void publish(const MappingJob &job, bool force) {
        auto now=Clock::now();
        if (!force && std::chrono::duration<double>(now-lastPublish_).count()<(chunkPreview_?.35:.8)) return;
        std::map<int,Transform> poses;
        std::multimap<int,Link> links;
        map_.getGraph(poses,links,true,true);
        if(poses.empty())return;
        ++revision_;
        const bool incremental=chunkPreview_&&!force;
        std::string name;
        size_t count=0;
        if(!incremental) {
            auto surface=mergedSurface(poses);
            if(surface.empty())return;
            name="cloud-"+std::to_string(revision_)+".ply";
            count=writeCloud(surface,name,250000);
        }else {
            for(const auto &[id,pose]:poses)count+=chunkCounts_[id];
        }
        std::ofstream manifest(output_/"graph.json.partial");
        manifest << std::setprecision(17) << "{\"revision\":" << revision_
                 << ",\"cloud\":\"" << name << "\",\"points\":" << count
                 << ",\"nodes\":" << poses.size() << ",\"frame\":" << job.header.frame
                 << ",\"capture_wall_s\":" << job.header.captureWall
                 << ",\"published_wall_s\":" << wallSeconds()
                 << ",\"loop_id\":" << map_.getLoopClosureId()
                 << ",\"mapping_replaced\":" << replaced_.load() << ",\"first_camera\":";
        writeMatrix(manifest,camera_.localTransform());
        manifest << ",\"incremental\":" << (incremental?"true":"false") << ",\"poses\":[";
        bool first=true;
        for (const auto &[id,pose]:poses) {
            if (!first) manifest << ',';
            first=false;
            manifest << "[" << id << ',';
            writeMatrix(manifest,pose*camera_.localTransform());
            manifest << ']';
        }
        manifest << "]}";
        manifest.close();
        fs::rename(output_/"graph.json.partial",output_/"graph.json");
        if (revision_>10) fs::remove(output_/("cloud-"+std::to_string(revision_-10)+".ply"));
        lastPublish_=now;
    }

    void run() {
        try {
            std::ofstream timing(output_/"mapping.jsonl");
            std::unique_ptr<MappingJob> last;
            while (true) {
                std::unique_ptr<MappingJob> job;
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    condition_.wait(lock,[&]{return stopped_ || pending_;});
                    if (!pending_ && stopped_) break;
                    job=std::move(pending_);
                }
                auto began=Clock::now();
                if (map_.process(job->data,job->pose,job->covariance)) {
                    auto mapped=Clock::now();
                    if (map_.getLastLocationId()!=job->data.id())
                        throw std::runtime_error("map node identity mismatch");
                    bool recoveryLinked=false;
                    if(job->recoveryAnchor && map_.getLocalOptimizedPoses().count(job->recoveryAnchor)) {
                        cv::Mat covariance=job->recoveryCovariance+cv::Mat::eye(6,6,CV_64F)*1e-6;
                        cv::Mat information;
                        cv::invert(covariance,information,cv::DECOMP_SVD);
                        recoveryLinked=map_.addLink(Link(job->recoveryAnchor,job->data.id(),Link::kGlobalClosure,
                                                        job->recoveryTransform,information));
                    }
                    {
                        std::lock_guard<std::mutex> lock(mutex_);
                        knownNodes_.insert(job->data.id());
                    }
                    clouds_[job->data.id()]=localCloud(*job);
                    if(chunkPreview_){
                        int id=job->data.id();
                        chunkCounts_[id]=writeCloud(*clouds_[id],"part-"+std::to_string(id)+".ply",1400);
                    }
                    int previousRevision=revision_;
                    publish(*job,false);
                    timing << "{\"frame\":" << job->header.frame
                           << ",\"rtab_ms\":" << std::chrono::duration<double,std::milli>(mapped-began).count()
                           << ",\"publish_ms\":" << std::chrono::duration<double,std::milli>(Clock::now()-mapped).count()
                           << ",\"age_ms\":" << (wallSeconds()-job->header.captureWall)*1000
                           << ",\"published\":" << (previousRevision!=revision_?"true":"false")
                           << ",\"recovery_linked\":" << (recoveryLinked?"true":"false")
                           << "}" << std::endl;
                    last=std::move(job);
                }
            }
            if (last) publish(*last,true);
            map_.close();
        } catch (const std::exception &error) {
            failed_=true;
            std::ofstream(output_/"mapping-error.txt") << error.what();
        }
    }

    fs::path output_;
    CameraModel camera_;
    Rtabmap map_;
    std::map<int,Cloud::Ptr> clouds_;
    std::map<int,size_t> chunkCounts_;
    bool chunkPreview_=false;
    bool adaptiveKeys_=false;
    Transform lastQueuedPose_;
    std::mutex mutex_;
    std::condition_variable condition_;
    std::thread worker_;
    std::unique_ptr<MappingJob> pending_;
    std::set<int> knownNodes_;
    bool stopped_=false;
    std::atomic<bool> failed_{false};
    std::atomic<int> replaced_{0};
    double lastQueued_=-1e20;
    int revision_=0;
    Clock::time_point lastPublish_{};
};

int main(int argc,char **argv) {
    try {
        if (argc!=4) throw std::runtime_error("native_connected OUTPUT CALIBRATION_YAML PARAMETERS_TXT");
        fs::path output=argv[1];
        fs::create_directories(output);
        cv::FileStorage calibration(argv[2],cv::FileStorage::READ);
        int width=calibration["width"], height=calibration["height"];
        CameraModel camera(static_cast<double>(calibration["fx"]),static_cast<double>(calibration["fy"]),
                           static_cast<double>(calibration["cx"]),static_cast<double>(calibration["cy"]),
                           CameraModel::opticalRotation(),0.,cv::Size(width,height));
        ParametersMap parameters;
        std::ifstream settings(argv[3]);
        if(!settings)throw std::runtime_error("cannot read scan settings");
        std::string line;
        while (std::getline(settings,line)) {
            if(!line.empty() && line.back()=='\r')line.pop_back();
            auto split=line.find('=');
            if (!line.empty() && line[0]!='#' && split!=std::string::npos)
                parameters[line.substr(0,split)]=line.substr(split+1);
        }
        parameters.erase("Wear/TrackingWidth");
        parameters.erase("Wear/BufferedInput");
        parameters.erase("Wear/Pipeline");
        parameters.erase("Wear/TargetHz");
        parameters.erase("Wear/CachedProjection");
        parameters.erase("Wear/ReturnView");
        bool enableRecovery=parameters["Recovery/Enabled"]=="1";
        parameters.erase("Recovery/Enabled");
        bool useWorker=parameters["Recovery/Async"]=="1";
        parameters.erase("Recovery/Async");
        bool enableGyro=parameters["Wear/GyroPrior"]=="1";
        parameters.erase("Wear/GyroPrior");
        bool useShortMotion=parameters["Wear/ShortMotion"]=="1";
        parameters.erase("Wear/ShortMotion");
        bool gyroFallbackOnly=parameters["Wear/GyroFallbackOnly"]=="1";
        parameters.erase("Wear/GyroFallbackOnly");
        bool visualFallbackPrior=parameters["Wear/RgbdFallbackPrior"]=="1";
        parameters.erase("Wear/RgbdFallbackPrior");
        bool localPass=parameters["Wear/LocalPass"]=="1";
        parameters.erase("Wear/LocalPass");
        bool enhance=parameters["Wear/Contrast"]=="1";
        parameters.erase("Wear/Contrast");
        bool useDense=parameters["Wear/DenseHint"]=="1";
        parameters.erase("Wear/DenseHint");
        bool saveLocal=parameters["Wear/LocalSegments"]=="1";
        parameters.erase("Wear/LocalSegments");
        auto contrast=cv::createCLAHE(2.0,cv::Size(6,4));
        parameters["Odom/ResetCountdown"]="0";
        ULogger::setLevel(ULogger::kError);
        cv::setNumThreads(2);
        std::unique_ptr<Odometry> odometry(Odometry::create(parameters));
        std::unique_ptr<Mapper> mapper;
        if(!localPass)mapper=std::make_unique<Mapper>(output,camera,parameters);
        if(localPass)enableRecovery=false;
        std::unique_ptr<OldViewRecovery> recovery;
        std::unique_ptr<AsyncRecovery> asyncRecovery;
        if(enableRecovery && useWorker)asyncRecovery=std::make_unique<AsyncRecovery>(camera,parameters);
        else if(enableRecovery)recovery=std::make_unique<OldViewRecovery>(camera,parameters);
        std::cout << "{\"ready\":true,\"gyro_protocol\":" << (enableGyro?"true":"false") << "}" << std::endl;
        int consecutiveLost=0;
        int episode=0;
        ShortMotion shortMotion(camera);
        std::unique_ptr<DenseHint> dense;
        if(useDense)dense=std::make_unique<DenseHint>(camera);
        std::unique_ptr<LocalSegments> localSegments;
        if(saveLocal && !localPass)localSegments=std::make_unique<LocalSegments>(output,camera,parameters);
        bool initialized=false;
        double lastReliableStamp=0;
        Transform lastTrustedPose;
        double lastPriorRetry=-1e20;
        Header header;
        while (std::cin.read(reinterpret_cast<char *>(&header),sizeof(header))) {
            auto started=Clock::now();
            bool hasGyro=header.magic==0x4759524f;
            if ((header.magic!=0x45594553 && !(hasGyro&&enableGyro)) || header.width!=uint32_t(width) || header.height!=uint32_t(height))
                throw std::runtime_error("input frame layout mismatch");
            Transform prior;
            if(hasGyro) {
                double fields[10];
                std::cin.read(reinterpret_cast<char *>(fields),sizeof(fields));
                if(!std::cin)throw std::runtime_error("truncated rotation prior");
                Eigen::Matrix3d R;
                for(int i=0;i<9;++i)R(i/3,i%3)=fields[i+1];
                double dt=header.stamp-fields[0];
                if(R.allFinite() && (R.transpose()*R-Eigen::Matrix3d::Identity()).norm()<.001 &&
                   std::abs(R.determinant()-1)<.001 && std::abs(fields[0]-lastReliableStamp)<1e-5 && dt>0 && dt<.351) {
                    auto baseR=camera.localTransform().toEigen4f().block<3,3>(0,0).eval().cast<double>().eval();
                    Eigen::Matrix3d body=baseR*R*baseR.transpose();
                    const auto &velocity=odometry->getVelocityGuess();
                    Eigen::Vector3d travel=Eigen::Vector3d::Zero();
                    if(!velocity.isNull())travel=Eigen::Vector3d(velocity.x(),velocity.y(),velocity.z())*dt;
                    if(!travel.allFinite() || travel.norm()>2.5*dt)travel.setZero();
                    prior=Transform(body(0,0),body(0,1),body(0,2),travel.x(),
                                    body(1,0),body(1,1),body(1,2),travel.y(),
                                    body(2,0),body(2,1),body(2,2),travel.z());
                }
            }
            cv::Mat color(height,width,CV_8UC3), rawDepth(height,width,CV_32FC1);
            std::cin.read(reinterpret_cast<char *>(color.data),color.total()*color.elemSize());
            std::cin.read(reinterpret_cast<char *>(rawDepth.data),rawDepth.total()*rawDepth.elemSize());
            if (!std::cin) throw std::runtime_error("truncated RGB-D frame");
            // 邻域深度一致时，仅为特征定位填小孔；发布点云始终用原始有效深度。
            cv::Mat near,far,filled=rawDepth.clone();
            cv::Mat positive=rawDepth.clone();
            positive.setTo(std::numeric_limits<float>::infinity(),rawDepth<=0);
            cv::erode(positive,near,cv::Mat());
            cv::dilate(rawDepth,far,cv::Mat());
            cv::Mat mask=(rawDepth==0)&(near>.2)&(near<6)&(far>=near)&((far-near)<(.03+.01*far));
            near.copyTo(filled,mask);
            cv::Mat trackingImage=color;
            if(enhance) {
                cv::Mat gray,normalized;
                cv::cvtColor(color,gray,cv::COLOR_BGR2GRAY);
                contrast->apply(gray,normalized);
                trackingImage=normalized;
            }
            SensorData data(trackingImage,filled,camera,int(header.frame),header.stamp);
            OdometryInfo info;
            Transform offeredGyro=prior;
            if(gyroFallbackOnly)prior=Transform();
            bool gyroApplied=!prior.isNull();
            bool rgbdRetried=false;
            bool denseApplied=false;
            if(dense) {
                Transform candidate=dense->prediction(color,rawDepth,header.stamp);
                if(prior.isNull()&&!candidate.isNull()){prior=candidate;denseApplied=true;}
            }
            Transform pose=odometry->process(data,prior,&info);
            // 常规视觉成功时保留原结果。只对尚未写入里程计地图的同一失败帧尝试有依据的运动先验。
            if(pose.isNull() && initialized && header.stamp-lastPriorRetry>=.075) {
                const bool inertialRetry=gyroFallbackOnly&&!offeredGyro.isNull();
                Transform retry=inertialRetry?offeredGyro:Transform();
                if(retry.isNull()&&visualFallbackPrior)retry=shortMotion.prior(data,rawDepth,lastTrustedPose);
                if(!retry.isNull()){
                    lastPriorRetry=header.stamp;
                    rgbdRetried=!inertialRetry;
                    if(inertialRetry)gyroApplied=true;
                    OdometryInfo alternate;
                    auto rescued=odometry->process(data,retry,&alternate);
                    if(!rescued.isNull()){pose=rescued;info=alternate;}
                }
            }
            // 初始只剩二十余个特征的样本无法续跟，等待较充分的初始纹理再建参考。
            bool initializing=!initialized && !pose.isNull() && info.features<80;
            if(initializing) {
                odometry->reset();
                pose=Transform();
            }
            if(!pose.isNull()) initialized=true;
            consecutiveLost=pose.isNull() && initialized?consecutiveLost+1:0;
            std::optional<RecoveryPose> recovered;
            if(consecutiveLost==1)++episode;
            int secondReference=0;
            if(useShortMotion && consecutiveLost>0) {
                recovered=shortMotion.estimate(data,rawDepth,secondReference);
            }
            if(!recovered && (recovery || asyncRecovery) && consecutiveLost>=2) {
                auto known=mapper->knownNodes();
                recovered=asyncRecovery?asyncRecovery->find(data,rawDepth,known,episode):recovery->find(data,rawDepth,known);
            }
            if(recovered) {
                    odometry->reset(recovered->pose);
                    pose=odometry->process(data,&info);
                    if(!pose.isNull()) {
                        info.reg.covariance=recovered->covariance.clone();
                        consecutiveLost=0;
                        shortMotion.clear();
                    }else recovered.reset();
            }
            if(consecutiveLost==1 || consecutiveLost==20)
                std::cerr << "lost frame " << header.frame << ": " << info.reg.rejectedMsg << '\n';
            if(localSegments && initialized)
                localSegments->observe(data,color,filled,rawDepth,!pose.isNull());
            double trackingMs=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
            bool queued=false;
            if (!pose.isNull()) {
                lastReliableStamp=header.stamp;
                lastTrustedPose=pose;
                if(dense)dense->accept();
                MappingJob job{data,rawDepth,pose,info.reg.covariance.clone(),header,color};
                if(recovered) {
                    job.recoveryAnchor=recovered->anchor;
                    job.recoveryTransform=recovered->relative;
                    job.recoveryCovariance=recovered->covariance.clone();
                }
                if(mapper)queued=mapper->submit(std::move(job));
                if((useShortMotion||visualFallbackPrior) && !recovered && info.reg.inliers>=30)
                    shortMotion.remember(data,rawDepth,pose,visualFallbackPrior?.045:.10);
                if(recovery && queued)recovery->remember(data,rawDepth,pose);
                if(asyncRecovery && queued)asyncRecovery->remember(data,rawDepth,pose);
            }
            std::cout << std::setprecision(17) << "{\"frame\":" << header.frame
                      << ",\"tracking\":" << (!pose.isNull()?"true":"false")
                      << ",\"initializing\":" << (initializing?"true":"false")
                      << ",\"track_ms\":" << trackingMs << ",\"inliers\":" << info.reg.inliers
                      << ",\"features\":" << info.features << ",\"local_map_features\":" << info.localMapSize
                      << ",\"bundle_ms\":" << info.localBundleTime*1000
                      << ",\"gyro_prior_used\":" << (gyroApplied?"true":"false")
                      << ",\"gyro_prior_available\":" << (!offeredGyro.isNull()?"true":"false")
                      << ",\"rgbd_prior_retry\":" << (rgbdRetried?"true":"false")
                      << ",\"dense_prior_used\":" << (denseApplied?"true":"false")
                      << ",\"relocalized\":" << (recovered?"true":"false")
                      << ",\"recovery_anchor\":" << (recovered?recovered->anchor:0)
                      << ",\"recovery_inliers\":" << (recovered?recovered->inliers:0)
                      << ",\"recovery_transfer_hops\":" << (recovered?recovered->transferHops:0)
                      << ",\"sift_return\":" << (recovered&&recovered->siftReturn?"true":"false")
                      << ",\"short_motion_second_anchor\":" << (recovered?secondReference:0)
                      << ",\"ready_wall_s\":" << wallSeconds()
                      << ",\"map_queued\":" << (queued?"true":"false") << ",\"pose\":";
            if (pose.isNull()) std::cout << "null";
            else writeMatrix(std::cout,pose*camera.localTransform());
            std::cout << "}" << std::endl;
        }
        if(localSegments){localSegments->close();localSegments->check();}
        if(mapper)mapper->close();
        if (fs::exists(output/"mapping-error.txt")) throw std::runtime_error("mapping failed");
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
    return 0;
}
