//
//  PostProcess.c
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#include "PostProcess.h"
#include <cmath>
#include <iostream>

namespace Engine {

    // YOLOX 的三个步长层级
    const std::vector<int> STRIDES = {8, 16, 32};
    const int MODEL_INPUT_W = 416;
    const int MODEL_INPUT_H = 416;
    const int NUM_CLASSES = 80; // COCO 数据集

    // 生成网格坐标 (例如: 0,0  0,1  0,2 ...)
    // 这一步其实可以缓存起来加速，但现在先实时算
    void GenerateGridsAndStride(std::vector<int>& grid_x, std::vector<int>& grid_y, std::vector<int>& stride_val) {
        for (int stride : STRIDES) {
            int num_grid_y = MODEL_INPUT_H / stride;
            int num_grid_x = MODEL_INPUT_W / stride;
            for (int y = 0; y < num_grid_y; ++y) {
                for (int x = 0; x < num_grid_x; ++x) {
                    grid_x.push_back(x);
                    grid_y.push_back(y);
                    stride_val.push_back(stride);
                }
            }
        }
    }

    std::vector<Detection> PostProcessor::Decode(const std::vector<float>& outputBlob, float confThreshold, float nmsThreshold) {
        std::vector<Detection> proposals;
        std::vector<int> grid_x;
        std::vector<int> grid_y;
        std::vector<int> strides;

        // 1. 生成网格 (8400个)
        GenerateGridsAndStride(grid_x, grid_y, strides);

        // 2. 遍历每一个网格的预测结果
        // outputBlob 的排列通常是: [grid0_85nums, grid1_85nums, ...]
        // 也就是每 85 个数是一组
        const int num_anchors = grid_x.size(); // 应该是 8400
        const int num_attributes = 5 + NUM_CLASSES; // 85

        const float* ptr = outputBlob.data();

        for (int i = 0; i < num_anchors; ++i) {
            // 指向当前网格的数据起点
            const float* current_ptr = ptr + i * num_attributes;

            // 提取 Objectness (物体置信度)
            float box_objectness = current_ptr[4];
            
            // ⚡️ 快速过滤：如果连物体都不是，直接跳过，省时间
            if (box_objectness < confThreshold) continue;

            // 寻找类别概率最大的那一个
            int class_id = 0;
            float max_class_score = 0.0f;
            for (int c = 0; c < NUM_CLASSES; ++c) {
                float score = current_ptr[5 + c];
                if (score > max_class_score) {
                    max_class_score = score;
                    class_id = c;
                }
            }

            // 最终得分 = 物体置信度 * 类别概率
            float final_score = box_objectness * max_class_score;

            // 再次过滤
            if (final_score < confThreshold) continue;

            // --- 💡 解码坐标 ---
            float t_x = current_ptr[0];
            float t_y = current_ptr[1];
            float t_w = current_ptr[2];
            float t_h = current_ptr[3];
            int stride = strides[i];

            // 还原到 640x640 上的坐标
            float cx = (t_x + grid_x[i]) * stride;
            float cy = (t_y + grid_y[i]) * stride;
            float w  = std::exp(t_w) * stride;
            float h  = std::exp(t_h) * stride;

            // 转换成左上角坐标 (x, y) 用于 OpenCV
            int x = static_cast<int>(cx - w / 2.0f);
            int y = static_cast<int>(cy - h / 2.0f);

            Detection det;
            det.class_id = class_id;
            det.confidence = final_score;
            det.box = cv::Rect(x, y, (int)w, (int)h);
            proposals.push_back(det);
        }

        // 3. NMS (非极大值抑制) - 去除重叠框
        // 这是一个体力活，好在 OpenCV 帮我们写好了
        std::vector<int> indices;
        std::vector<cv::Rect> boxes;
        std::vector<float> scores;

        for (auto& det : proposals) {
            boxes.push_back(det.box);
            scores.push_back(det.confidence);
        }

        cv::dnn::NMSBoxes(boxes, scores, confThreshold, nmsThreshold, indices);

        // 4. 收集最终结果
        std::vector<Detection> final_results;
        for (int idx : indices) {
            final_results.push_back(proposals[idx]);
        }

        return final_results;
    }
}
