// 与图像SDK进程隔离，仅打开指定D435i的陀螺仪。stdin关闭即释放传感器。
#include <librealsense2/rs.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <limits>
#include <poll.h>
#include <string>
#include <thread>

int main(int argc,char **argv) {
    try {
        if(argc!=3)throw std::runtime_error("usb_gyro SERIAL MAX_SECONDS");
        int seconds=std::stoi(argv[2]);
        if(seconds<1 || seconds>400)throw std::runtime_error("invalid limit");
        rs2::context context;
        rs2::device device;
        for(auto item:context.query_devices()) {
            if(item.supports(RS2_CAMERA_INFO_SERIAL_NUMBER) && argv[1]==std::string(item.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)))device=item;
        }
        if(!device)throw std::runtime_error("device not accessible");
        rs2::sensor motion;
        rs2::stream_profile gyro,depth,color;
        for(auto sensor:device.query_sensors())for(auto p:sensor.get_stream_profiles()) {
            if(p.stream_type()==RS2_STREAM_GYRO && p.format()==RS2_FORMAT_MOTION_XYZ32F &&
               (!gyro || std::abs(p.fps()-200)<std::abs(gyro.fps()-200))){gyro=p;motion=sensor;}
            auto v=p.as<rs2::video_stream_profile>();
            if(v && p.stream_type()==RS2_STREAM_COLOR && v.width()==1280 && v.height()==720 && p.fps()==15)color=p;
            if(v && p.stream_type()==RS2_STREAM_DEPTH && v.width()==640 && v.height()==480 && p.fps()==15)depth=p;
        }
        if(!gyro || !depth || !color)throw std::runtime_error("configured gyro/color/depth profiles unavailable");
        auto d2c=depth.get_extrinsics_to(color);
        float previous=-1;
        if(motion.supports(RS2_OPTION_GLOBAL_TIME_ENABLED)){
            previous=motion.get_option(RS2_OPTION_GLOBAL_TIME_ENABLED);
            if(previous==0)motion.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED,1.f);
        }
        std::cout << std::setprecision(17) << "{\"serial\":\"" << argv[1] << "\",\"hz\":" << gyro.fps() << ",\"rotation_column_major\":[";
        for(int i=0;i<9;++i)std::cout<<(i?",":"")<<d2c.rotation[i];
        std::cout << "]}" << std::endl;
        motion.open(gyro);
        try {
            motion.start([](rs2::frame frame){
                auto f=frame.as<rs2::motion_frame>();
                if(!f)return;
                auto rate=f.get_motion_data();
                if(!std::isfinite(rate.x)||!std::isfinite(rate.y)||!std::isfinite(rate.z))return;
                const char *clock=frame.get_frame_timestamp_domain()==RS2_TIMESTAMP_DOMAIN_GLOBAL_TIME?"timestamp_domain.global_time":
                    frame.get_frame_timestamp_domain()==RS2_TIMESTAMP_DOMAIN_SYSTEM_TIME?"timestamp_domain.system_time":"timestamp_domain.hardware_clock";
                std::cout<<"["<<f.get_timestamp()<<",\""<<clock<<"\",["<<rate.x<<","<<rate.y<<","<<rate.z<<"],"<<f.get_frame_number()<<"]"<<std::endl;
            });
            auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(seconds);
            pollfd input{0,static_cast<short>(POLLIN|POLLHUP),0};
            while(std::chrono::steady_clock::now()<deadline && poll(&input,1,100)==0){}
            motion.stop();
        }catch(...){motion.close();throw;}
        motion.close();
        if(previous==0)motion.set_option(RS2_OPTION_GLOBAL_TIME_ENABLED,previous);
    }catch(const std::exception &error){std::cerr<<error.what()<<std::endl;return 1;}
    return 0;
}
