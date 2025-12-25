//
//  IDetector.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/16.
//

#pragma once
#include "Types.h"
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace Engine {

    // 这是一个抽象基类 (Interface)
    // 它不能被实例化，只能被继承
    class IDetector {
    public:
        virtual ~IDetector() = default;

        // 1. 初始化模型
        // modelPath: ONNX 文件路径
        // numThreads: 线程数 (CPU模式下有用)
        virtual bool Init(const std::string& modelPath, int numThreads = 4) = 0;

        // 2. 执行检测
        // 输入一张图，返回一堆 Object
        virtual std::vector<Object> Detect(const cv::Mat& image, float confThreshold = 0.45f) = 0;
    };

}
