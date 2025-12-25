#include "RKNNHandler.h"
#include <fstream>
#include <cstring>
#include <cstdlib>
#include "../../Core/Logger.h"

namespace Engine {

    RKNNHandler::RKNNHandler() {}

    RKNNHandler::~RKNNHandler() {
        if (ctx > 0) {
            rknn_destroy(ctx);
        }
        if (model_data) free(model_data);
        if (input_attrs) free(input_attrs);
        if (output_attrs) free(output_attrs);
    }

    unsigned char* RKNNHandler::LoadModelFile(const char* filename, int* model_size) {
        FILE* fp = fopen(filename, "rb");
        if (fp == nullptr) return nullptr;
        
        fseek(fp, 0, SEEK_END);
        int size = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        
        unsigned char* data = (unsigned char*)malloc(size);
        fread(data, 1, size, fp);
        fclose(fp);
        
        *model_size = size;
        return data;
    }

    bool RKNNHandler::Init(const std::string& modelPath) {
        Logger::Info("Loading RKNN Model: " + modelPath);

        // 1. 读取模型文件
        int model_len = 0;
        model_data = LoadModelFile(modelPath.c_str(), &model_len);
        if (!model_data) {
            Logger::Error("Failed to open model file!");
            return false;
        }

        // 2. 初始化 RKNN 上下文
        int ret = rknn_init(&ctx, model_data, model_len, 0, nullptr);
        if (ret < 0) {
            Logger::Error("rknn_init failed! Ret: " + std::to_string(ret));
            return false;
        }

        // 3. 查询输入输出数量
        ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret < 0) return false;

        Logger::Info("Model IO: Input=" + std::to_string(io_num.n_input) + 
                     ", Output=" + std::to_string(io_num.n_output));

        // 4. 获取输入输出属性 (形状、类型等)
        input_attrs = (rknn_tensor_attr*)malloc(sizeof(rknn_tensor_attr) * io_num.n_input);
        output_attrs = (rknn_tensor_attr*)malloc(sizeof(rknn_tensor_attr) * io_num.n_output);

        for (int i = 0; i < io_num.n_input; i++) {
            input_attrs[i].index = i;
            rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &(input_attrs[i]), sizeof(rknn_tensor_attr));
        }
        for (int i = 0; i < io_num.n_output; i++) {
            output_attrs[i].index = i;
            rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &(output_attrs[i]), sizeof(rknn_tensor_attr));
        }

        Logger::Info("✅ RKNN Init Success!");
        is_model_loaded = true;
        return true;
    }

    std::vector<float> RKNNHandler::Inference(unsigned char* inputData, int width, int height) {
        if (!is_model_loaded) return {};

        // 1. 设置输入
        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index = 0;
        inputs[0].type = RKNN_TENSOR_UINT8; // 此时我们直接传图片像素
        inputs[0].size = width * height * 3; // RGB 3通道
        inputs[0].fmt = RKNN_TENSOR_NHWC;    // OpenCV 默认是 NHWC
        inputs[0].buf = inputData;           // 直接指向 cv::Mat 的 data

        // 这里的内存操作是 "Zero-Copy" 的关键，直接把指针传给 NPU
        rknn_inputs_set(ctx, io_num.n_input, inputs);

        // 2. 运行推理 (NPU 开始工作)
        int ret = rknn_run(ctx, nullptr);
        if (ret < 0) {
            Logger::Error("rknn_run failed!");
            return {};
        }

        // 3. 获取输出
        rknn_output outputs[io_num.n_output];
        memset(outputs, 0, sizeof(outputs));
        for (int i = 0; i < io_num.n_output; i++) {
            outputs[i].want_float = 1; // 强行要求 NPU 帮我们转回 float，方便后处理
        }
        
        rknn_outputs_get(ctx, io_num.n_output, outputs, nullptr);

        // 4. 把所有输出拼成一个大的 vector<float> 给后处理用
        // 注意：YOLOX 通常有 3 个输出头 (8倍, 16倍, 32倍下采样)
        // 这里我们需要把它们按顺序拼起来，或者以后修改后处理逻辑分别处理
        // 为了兼容你现在的代码，我们先简单粗暴地拼成一个大数组
        
        std::vector<float> result;
        for (int i = 0; i < io_num.n_output; i++) {
            float* buffer = (float*)outputs[i].buf;
            int count = outputs[i].size / sizeof(float); // 元素个数
            result.insert(result.end(), buffer, buffer + count);
        }

        // 5. 释放 NPU 的输出内存
        rknn_outputs_release(ctx, io_num.n_output, outputs);

        return result;
    }
}