//
//  PostProcess.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/16.
//

#pragma once
#include <opencv2/opencv.hpp>
#include <vector>

namespace Engine {
    struct Detection {
        int class_id;       // 类别 (0:人, 1:自行车...)
        float confidence;   // 置信度 (0.0 ~ 1.0)
        cv::Rect box;       // 框的位置 (x, y, w, h)
    };

    class PostProcessor {
    public:
        // 核心函数：输入 714000 个 float，输出几个 Detection
        static std::vector<Detection> Decode(
            const std::vector<float>& outputBlob,
            float confThreshold,
            float nmsThreshold
        );
    };
}
