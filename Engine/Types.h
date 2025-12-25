//
//  Types.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/16.
//

#pragma once
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

namespace Engine {

    // 📦 1. 定义一个通用的检测框结构
    struct BoundingBox {
        float x;      // 左上角 x
        float y;      // 左上角 y
        float width;  // 宽
        float height; // 高
    };

    // 📦 2. 定义一个通用的检测目标
    // 不管是 Yolo 还是 DETR，吐出来的必须是这个结构体
    struct Object {
        int id;             // 类别 ID (0, 1, 2...)
        std::string label;  // 类别名称 ("person", "car"...)
        float confidence;   // 置信度 (0.0 - 1.0)
        BoundingBox box;    // 位置
        cv::Scalar color;   // 用于画图的颜色
    };

}
