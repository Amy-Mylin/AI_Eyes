// 只读取指定的厂商录像设备，不枚举、不打开现场相机，也不启动播放。
#include <librealsense2/rs.hpp>
#include <filesystem>
#include <iostream>
#include <iomanip>

int main(int argc,char **argv){
    try{
        if(argc!=2 || !std::filesystem::is_regular_file(argv[1]))return 2;
        rs2::context context;
        rs2::playback playback=context.load_device(argv[1]);
        rs2::stream_profile depth,color,gyro;
        double scale=0;
        for(auto sensor:playback.query_sensors()){
            if(sensor.supports(RS2_OPTION_DEPTH_UNITS))scale=sensor.get_option(RS2_OPTION_DEPTH_UNITS);
            for(auto p:sensor.get_stream_profiles()){
                if(p.stream_type()==RS2_STREAM_DEPTH)depth=p;
                if(p.stream_type()==RS2_STREAM_COLOR)color=p;
                if(p.stream_type()==RS2_STREAM_GYRO)gyro=p;
            }
        }
        if(!depth || !color || !gyro || !(scale>0))throw std::runtime_error("recording calibration incomplete");
        auto ext=depth.get_extrinsics_to(color);
        std::cout<<std::setprecision(17)<<"{\"serial\":\""<<playback.get_info(RS2_CAMERA_INFO_SERIAL_NUMBER)<<"\",\"depth_scale_m\":"<<scale;
        for(const auto &entry:{std::make_pair("color",color),std::make_pair("depth",depth)}){
            auto k=entry.second.as<rs2::video_stream_profile>().get_intrinsics();
            std::cout<<",\""<<entry.first<<"\":{\"width\":"<<k.width<<",\"height\":"<<k.height<<",\"fx\":"<<k.fx<<",\"fy\":"<<k.fy
                     <<",\"ppx\":"<<k.ppx<<",\"ppy\":"<<k.ppy<<",\"model\":\"distortion."<<
                     (k.model==RS2_DISTORTION_INVERSE_BROWN_CONRADY?"inverse_brown_conrady":k.model==RS2_DISTORTION_NONE?"none":"brown_conrady")
                     <<"\",\"coeffs\":[";
            for(int i=0;i<5;++i)std::cout<<(i?",":"")<<k.coeffs[i];
            std::cout<<"]}";
        }
        std::cout<<",\"depth_to_color\":{\"rotation\":[";
        for(int i=0;i<9;++i)std::cout<<(i?",":"")<<ext.rotation[i];
        std::cout<<"],\"translation\":[";
        for(int i=0;i<3;++i)std::cout<<(i?",":"")<<ext.translation[i];
        std::cout<<"]}}\n";
    }catch(const std::exception &error){std::cerr<<error.what()<<'\n';return 1;}
}
