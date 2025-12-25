//
//  PreProcess.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#pragma once
#include <opencv2/opencv.hpp>

namespace Engine {

    struct ProcessedFrame {
        std::vector<float> blob; // 最终给模型的 float 数组 (CHW 格式)
        float scale;             // 缩放比例
        int inputSize;           // 模型需要的尺寸
    };

    class ImageProcessor {
    public:
        static ProcessedFrame PreProcess(const cv::Mat& originalImage, int targetSize = 640);
        
    private:
        static cv::Mat Letterbox(const cv::Mat& src, int targetSize, float& outScale);
    };

}
