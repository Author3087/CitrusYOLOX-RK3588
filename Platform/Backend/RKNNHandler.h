#pragma once
#include <string>
#include <vector>
#include <iostream>
#include "rknn_api.h" // 引用刚才下载的 SDK 头文件

namespace Engine {

    class RKNNHandler {
    private:
        rknn_context ctx = 0;           // NPU 上下文句柄
        bool is_model_loaded = false;
        
        // 模型的输入输出信息
        rknn_input_output_num io_num;
        rknn_tensor_attr* input_attrs = nullptr;
        rknn_tensor_attr* output_attrs = nullptr;

        unsigned char* model_data = nullptr; // 模型文件内存

    public:
        RKNNHandler();
        ~RKNNHandler();

        // 初始化：加载 .rknn 模型
        bool Init(const std::string& modelPath);

        // 推理：输入 RGB 数据，输出推理结果
        // 注意：RKNN通常要求输入是 uint8 (0-255)，内部自动量化
        // 所以这里我们输入改成 unsigned char* (也就是 cv::Mat.data)
        std::vector<float> Inference(unsigned char* inputData, int width, int height);
    
    private:
        // 辅助函数：读取文件二进制
        unsigned char* LoadModelFile(const char* filename, int* model_size);
    };
}