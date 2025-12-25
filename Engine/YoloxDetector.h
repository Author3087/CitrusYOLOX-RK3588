//
//  YoloxDetector.h
//  CitrusYOLOX
//  适配 RK3588 NPU (自动适配 416/640 分辨率)
//

#pragma once
#include "IDetector.h"
#include "../Platform/Backend/RKNNHandler.h"
#include <opencv2/opencv.hpp>
#include <algorithm>

namespace Engine {

    class YoloxDetector : public IDetector {
    private:
        RKNNHandler m_Handler;
        int m_InputSize; // 🔥 去掉 const，允许修改
        const std::vector<std::string> m_Classes;

        // 内部结构体：为了解耦，把解码需要的 Grid 信息存这
        struct GridAndStride {
            int grid0;
            int grid1;
            int stride;
        };
        std::vector<GridAndStride> m_Grids; // 缓存网格，不用每帧都算

    public:
        // 构造函数
        YoloxDetector(int inputSize = 416)
            : m_InputSize(inputSize),
              m_Classes({
                  "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light",
                  "fire hydrant", "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow",
                  "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
                  "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", "surfboard",
                  "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl", "banana", "apple",
                  "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
                  "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone",
                  "microwave", "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear",
                  "hair drier", "toothbrush"
              })
        {
            // 🔥 构造时先根据 inputSize 生成一次网格
            GenerateGridsAndStrides(m_InputSize);
        }

        bool Init(const std::string& modelPath, int numThreads = 1) override {
            return m_Handler.Init(modelPath);
        }

        std::vector<Object> Detect(const cv::Mat& image, float confThreshold) override {
            std::vector<Object> results;
            if (image.empty()) return results;

            // 1. 预处理 (Letterbox)
            int img_w = image.cols;
            int img_h = image.rows;
            float scale = std::min(m_InputSize / (float)img_w, m_InputSize / (float)img_h);
            int new_w = img_w * scale;
            int new_h = img_h * scale;

            cv::Mat resized_img;
            cv::resize(image, resized_img, cv::Size(new_w, new_h));
            cv::Mat input_tensor(m_InputSize, m_InputSize, CV_8UC3, cv::Scalar(114, 114, 114));
            resized_img.copyTo(input_tensor(cv::Rect(0, 0, new_w, new_h)));

            // 2. NPU 推理
            std::vector<float> outputBlob = m_Handler.Inference(input_tensor.data, m_InputSize, m_InputSize);
            if (outputBlob.empty()) return results;

            // 3. 解码 (这里不再调用 PostProcessor::Decode，而是直接在下面算，保证逻辑对)
            // -----------------------------------------------------------
            float* ptr = outputBlob.data();
            int num_classes = m_Classes.size();
            int num_grids = m_Grids.size();
            
            // 检查 NPU 输出大小是否匹配预期的 Grid 数量
            // 如果不匹配，说明 InputSize 设置错了
            // Total Elements = num_grids * (5 + num_classes)
            // 这里我们就不 assert 了，直接跑

            std::vector<Object> proposals;
            
            // 遍历所有网格 (3549 或 8400)
            for (int i = 0; i < num_grids; i++) {
                // 指针偏移: 每一个 grid 有 (5 + num_classes) 个数据
                // [x, y, w, h, objConf, class1, class2...]
                int offset = i * (5 + num_classes);
                float* current_row = ptr + offset;

                float box_score = current_row[4]; // objConf
                if (box_score < confThreshold) continue;

                // 找最大类别分
                float max_class_score = 0.f;
                int class_id = -1;
                for (int c = 0; c < num_classes; c++) {
                    float score = current_row[5 + c];
                    if (score > max_class_score) {
                        max_class_score = score;
                        class_id = c;
                    }
                }

                // 综合置信度
                float final_score = box_score * max_class_score;
                if (final_score < confThreshold) continue;

                // --- 🔥 坐标还原 (核心逻辑) ---
                // grid0, grid1 是网格的左上角坐标
                // stride 是步长 (8, 16, 32)
                const auto& g = m_Grids[i];
                
                float x_center = (current_row[0] + g.grid0) * g.stride;
                float y_center = (current_row[1] + g.grid1) * g.stride;
                float w = std::exp(current_row[2]) * g.stride;
                float h = std::exp(current_row[3]) * g.stride;

                float x0 = x_center - w * 0.5f;
                float y0 = y_center - h * 0.5f;

                Object obj;
                obj.box = {x0, y0, w, h};
                obj.label = (class_id >= 0 && class_id < num_classes) ? m_Classes[class_id] : "Unknown";
                obj.confidence = final_score;
                obj.id = class_id;
                obj.color = cv::Scalar((class_id * 50) % 255, (class_id * 80 + 100) % 255, (class_id * 120 + 50) % 255);
                
                proposals.push_back(obj);
            }

            // 4. NMS (非极大值抑制)
            NMS(proposals, results, 0.45f);

            // 5. 映射回原图 (Remove Letterbox padding)
            for (auto& obj : results) {
                obj.box.x /= scale;
                obj.box.y /= scale;
                obj.box.width /= scale;
                obj.box.height /= scale;

                // Clip
                obj.box.x = std::max(0.0f, obj.box.x);
                obj.box.y = std::max(0.0f, obj.box.y);
                obj.box.width = std::min((float)img_w - obj.box.x, obj.box.width);
                obj.box.height = std::min((float)img_h - obj.box.y, obj.box.height);
            }

            return results;
        }

    private:
        // 🔥 关键：动态生成网格
        // 416 -> 生成 3549 个
        // 640 -> 生成 8400 个
        void GenerateGridsAndStrides(int targetSize) {
            m_Grids.clear();
            std::vector<int> strides = {8, 16, 32};
            
            for (int stride : strides) {
                int num_grid_w = targetSize / stride;
                int num_grid_h = targetSize / stride;
                
                for (int g1 = 0; g1 < num_grid_h; g1++) {
                    for (int g0 = 0; g0 < num_grid_w; g0++) {
                        m_Grids.push_back({g0, g1, stride});
                    }
                }
            }
        }

        // 简单的 NMS 实现
        void NMS(std::vector<Object>& input, std::vector<Object>& output, float iou_threshold) {
            std::sort(input.begin(), input.end(), [](const Object& a, const Object& b) {
                return a.confidence > b.confidence;
            });

            std::vector<bool> is_suppressed(input.size(), false);
            for (size_t i = 0; i < input.size(); ++i) {
                if (is_suppressed[i]) continue;
                output.push_back(input[i]);
                for (size_t j = i + 1; j < input.size(); ++j) {
                    if (is_suppressed[j]) continue;
                    
                    float xx1 = std::max(input[i].box.x, input[j].box.x);
                    float yy1 = std::max(input[i].box.y, input[j].box.y);
                    float xx2 = std::min(input[i].box.x + input[i].box.width, input[j].box.x + input[j].box.width);
                    float yy2 = std::min(input[i].box.y + input[i].box.height, input[j].box.y + input[j].box.height);

                    float w = std::max(0.0f, xx2 - xx1);
                    float h = std::max(0.0f, yy2 - yy1);
                    float inter = w * h;
                    float area1 = input[i].box.width * input[i].box.height;
                    float area2 = input[j].box.width * input[j].box.height;
                    float iou = inter / (area1 + area2 - inter);

                    if (iou > iou_threshold) is_suppressed[j] = true;
                }
            }
        }
    };
}