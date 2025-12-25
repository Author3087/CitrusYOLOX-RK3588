//
//  ImageLoader.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#pragma once
#include <string>
#include <opencv2/opencv.hpp>

namespace Engine {

    class ImageLoader {
    public:
        static cv::Mat Load(const std::string& filepath);
    };

}
