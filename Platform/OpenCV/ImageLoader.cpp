//
//  ImageLoader.c
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#include "ImageLoader.h"
#include "../../Core/Logger.h"

namespace Engine {

    cv::Mat ImageLoader::Load(const std::string& filepath) {
        
        Logger::Info("Attempting to load image from: " + filepath);

        cv::Mat image = cv::imread(filepath, cv::IMREAD_COLOR);

        if (image.empty()) {
            Logger::Error("Failed to load image! Please check the path.");
            return cv::Mat();
        }

        std::string info = "Success! Loaded " +
                           std::to_string(image.cols) + "x" +
                           std::to_string(image.rows) +
                           " | Channels: " + std::to_string(image.channels());
        
        Logger::Info(info);

        return image;
    }

}
