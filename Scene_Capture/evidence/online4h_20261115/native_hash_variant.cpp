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
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Point = pcl::PointXYZRGB;
using Cloud = pcl::PointCloud<Point>;
using namespace rtabmap;

struct VoxelKey {
    int x,y,z;
    bool operator==(const VoxelKey &other) const {
        return x==other.x && y==other.y && z==other.z;
    }
};
struct VoxelHash {
    size_t operator()(const VoxelKey &key) const {
        return size_t(uint32_t(key.x))*73856093u ^ size_t(uint32_t(key.y))*19349663u ^ size_t(uint32_t(key.z))*83492791u;
    }
};
struct VoxelSum {
    double x=0,y=0,z=0;
    uint64_t red=0,green=0,blue=0,count=0;
};

Cloud hashVoxel(const Cloud &input) {
    std::unordered_map<VoxelKey,VoxelSum,VoxelHash> voxels;
    voxels.reserve(input.size()/4+1);
    for (const auto &point:input) {
        if (!pcl::isFinite(point)) continue;
        VoxelKey key{int(std::floor(point.x*25.f)),int(std::floor(point.y*25.f)),int(std::floor(point.z*25.f))};
        auto &sum=voxels[key];
        sum.x+=point.x;sum.y+=point.y;sum.z+=point.z;
        sum.red+=point.r;sum.green+=point.g;sum.blue+=point.b;++sum.count;
    }
    std::vector<std::pair<VoxelKey,VoxelSum>> ordered(voxels.begin(),voxels.end());
    std::sort(ordered.begin(),ordered.end(),[](const auto &left,const auto &right){
        const auto &a=left.first;const auto &b=right.first;
        if(a.z!=b.z)return a.z<b.z;
        if(a.y!=b.y)return a.y<b.y;
        return a.x<b.x;
    });
    Cloud output;
    output.reserve(ordered.size());
    for (const auto &[key,sum]:ordered) {
        Point point;
        point.x=sum.x/sum.count;point.y=sum.y/sum.count;point.z=sum.z/sum.count;
        point.r=sum.red/sum.count;point.g=sum.green/sum.count;point.b=sum.blue/sum.count;
        output.push_back(point);
    }
    return output;
}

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
};

class Mapper {
public:
    Mapper(const fs::path &output, const CameraModel &camera, ParametersMap parameters)
        : output_(output), camera_(camera) {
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
        if (job.header.stamp-lastQueued_<.45) return false;
        if (pending_) ++replaced_;
        lastQueued_=job.header.stamp;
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

private:
    Cloud::Ptr localCloud(const MappingJob &job) {
        auto cloud=Cloud::Ptr(new Cloud);
        const cv::Mat &color=job.data.imageRaw();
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

    void publish(const MappingJob &job, bool force) {
        auto now=Clock::now();
        if (!force && std::chrono::duration<double>(now-lastPublish_).count()<.8) return;
        std::map<int,Transform> poses;
        std::multimap<int,Link> links;
        map_.getGraph(poses,links,true,true);
        Cloud::Ptr merged(new Cloud);
        for (const auto &[id,pose]:poses) {
            auto found=clouds_.find(id);
            if (found==clouds_.end()) continue;
            Cloud transformed;
            pcl::transformPointCloud(*found->second,transformed,(pose*camera_.localTransform()).toEigen4f());
            *merged+=transformed;
        }
        Cloud surface=hashVoxel(*merged);
        if (force && std::getenv("AI_EYES_VALIDATE_VOXEL")) {
            pcl::VoxelGrid<Point> filter;
            filter.setInputCloud(merged);
            filter.setLeafSize(.04f,.04f,.04f);
            Cloud reference;
            filter.filter(reference);
            double maximum=0;
            if(reference.size()!=surface.size()) throw std::runtime_error("voxel validation count mismatch");
            for(size_t index=0;index<surface.size();++index) {
                double error=(reference[index].getVector3fMap()-surface[index].getVector3fMap()).norm();
                maximum=std::max(maximum,error);
            }
            std::ofstream(output_/"voxel-validation.json") << "{\"points\":" << surface.size() << ",\"max_centroid_difference_m\":" << maximum << "}";
            if(maximum>.001) throw std::runtime_error("voxel validation centroid mismatch");
        }
        if (surface.empty()) return;
        ++revision_;
        auto name="cloud-"+std::to_string(revision_)+".ply";
        auto temporary=output_/(name+".partial");
        std::ofstream asset(temporary,std::ios::binary);
        size_t step=std::max<size_t>(1,(surface.size()+249999)/250000);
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
        std::ofstream manifest(output_/"graph.json.partial");
        manifest << std::setprecision(17) << "{\"revision\":" << revision_
                 << ",\"cloud\":\"" << name << "\",\"points\":" << count
                 << ",\"nodes\":" << poses.size() << ",\"frame\":" << job.header.frame
                 << ",\"capture_wall_s\":" << job.header.captureWall
                 << ",\"published_wall_s\":" << wallSeconds()
                 << ",\"loop_id\":" << map_.getLoopClosureId()
                 << ",\"mapping_replaced\":" << replaced_.load() << ",\"first_camera\":";
        writeMatrix(manifest,camera_.localTransform());
        manifest << ",\"poses\":[";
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
                    clouds_[job->data.id()]=localCloud(*job);
                    publish(*job,false);
                    timing << "{\"frame\":" << job->header.frame
                           << ",\"rtab_ms\":" << std::chrono::duration<double,std::milli>(mapped-began).count()
                           << ",\"publish_ms\":" << std::chrono::duration<double,std::milli>(Clock::now()-mapped).count()
                           << ",\"age_ms\":" << (wallSeconds()-job->header.captureWall)*1000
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
    std::mutex mutex_;
    std::condition_variable condition_;
    std::thread worker_;
    std::unique_ptr<MappingJob> pending_;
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
        std::string line;
        while (std::getline(settings,line)) {
            auto split=line.find('=');
            if (!line.empty() && line[0]!='#' && split!=std::string::npos)
                parameters[line.substr(0,split)]=line.substr(split+1);
        }
        ULogger::setLevel(ULogger::kError);
        cv::setNumThreads(2);
        std::unique_ptr<Odometry> odometry(Odometry::create(parameters));
        Mapper mapper(output,camera,parameters);
        Header header;
        while (std::cin.read(reinterpret_cast<char *>(&header),sizeof(header))) {
            auto started=Clock::now();
            if (header.magic!=0x45594553 || header.width!=uint32_t(width) || header.height!=uint32_t(height))
                throw std::runtime_error("input frame layout mismatch");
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
            SensorData data(color,filled,camera,int(header.frame),header.stamp);
            OdometryInfo info;
            Transform pose=odometry->process(data,&info);
            double trackingMs=std::chrono::duration<double,std::milli>(Clock::now()-started).count();
            bool queued=false;
            if (!pose.isNull()) queued=mapper.submit({data,rawDepth,pose,info.reg.covariance.clone(),header});
            std::cout << std::setprecision(17) << "{\"frame\":" << header.frame
                      << ",\"tracking\":" << (!pose.isNull()?"true":"false")
                      << ",\"track_ms\":" << trackingMs << ",\"inliers\":" << info.reg.inliers
                      << ",\"features\":" << info.features << ",\"local_map_features\":" << info.localMapSize
                      << ",\"bundle_ms\":" << info.localBundleTime*1000
                      << ",\"ready_wall_s\":" << wallSeconds()
                      << ",\"map_queued\":" << (queued?"true":"false") << ",\"pose\":";
            if (pose.isNull()) std::cout << "null";
            else writeMatrix(std::cout,pose*camera.localTransform());
            std::cout << "}" << std::endl;
        }
        mapper.close();
        if (fs::exists(output/"mapping-error.txt")) throw std::runtime_error("mapping failed");
    } catch (const std::exception &error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
    return 0;
}
