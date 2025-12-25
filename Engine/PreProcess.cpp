//
//  PreProcess.c
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#include "PreProcess.h"
#include "../Core/Logger.h"

namespace Engine {

    cv::Mat ImageProcessor::Letterbox(const cv::Mat& src, int targetSize, float& outScale) {
        int w = src.cols;
        int h = src.rows;
        
        // 计算缩放比例：取宽和高中缩放幅度更小的那个，保证图片能完整塞进去
        outScale = std::min((float)targetSize / w, (float)targetSize / h);
        
        int newW = (int)(w * outScale);
        int newH = (int)(h * outScale);
        
        // 缩放图片
        cv::Mat resized;
        cv::resize(src, resized, cv::Size(newW, newH));
        
        // 创建一个全灰色的背景图 (YOLO 标准填充色是 114)
        cv::Mat out = cv::Mat(cv::Size(targetSize, targetSize), CV_8UC3, cv::Scalar(114, 114, 114));
        
        // 图贴在 (0,0) 开始的位置
        resized.copyTo(out(cv::Rect(0, 0, newW, newH)));
        
        return out;
    }

    ProcessedFrame ImageProcessor::PreProcess(const cv::Mat& originalImage, int targetSize) {
        if (originalImage.empty()) {
            Logger::Error("Input image is empty!");
            return {};
        }

        ProcessedFrame result;
        result.inputSize = targetSize;

        // --- 1. Letterbox 缩放 ---
        cv::Mat padded = Letterbox(originalImage, targetSize, result.scale);
        
        // --- 2. BGR 转 RGB ---
        // OpenCV 默认是 BGR，但大多数训练好的模型需要 RGB
        cv::Mat rgb;
        cv::cvtColor(padded, rgb, cv::COLOR_BGR2RGB);

        // --- 3. HWC 转 CHW + 归一化 (Blob 转换) ---
        // 这一步我们要把 cv::Mat (uint8) 变成 vector<float>
        // 并且要把内存布局从 [R G B, R G B] 变成 [R R R... G G G... B B B...]
        
        result.blob.resize(1 * 3 * targetSize * targetSize); // batch=1, channels=3
        
        // 获取数据指针
        float* blobPtr = result.blob.data();
        
        // 归一化系数 (YOLOX 通常不需要除以 255，或者看具体导出的模型)
        // ⚠️ 注意：这里如果不确定模型是否带 Norm，先不做 /255.0，或者保留 /1.0
        // 为了通用性，先假设模型需要 float 但不需要 mean/std (YOLOX 官方 Demo 逻辑)
        // 如果你的模型输出全乱码，大概率是这里需要改。
        
        for (int c = 0; c < 3; c++) { // 遍历 3 个通道
            for (int h = 0; h < targetSize; h++) { // 遍历高
                for (int w = 0; w < targetSize; w++) { // 遍历宽
                    // 获取像素值 (RGB)
                    // rgb.at<cv::Vec3b>(h, w)[c] 返回的是 uint8
                    float pixel = static_cast<float>(rgb.at<cv::Vec3b>(h, w)[c]);
                    
                    // 填充到 float 数组里
                    // 内存偏移量 = 通道 * 面大 + 行 * 宽 + 列
                    blobPtr[c * targetSize * targetSize + h * targetSize + w] = pixel;
                }
            }
        }
        
        Logger::Info("Pre-processing Done. Scale Factor: " + std::to_string(result.scale));
        return result;
    }

}
