#include "../Core/Application.h"
#include "../Core/EntryPoint.h"
#include "../Core/Logger.h"
#include "../Engine/YoloxDetector.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <thread>

class App : public Engine::Application {
public:
    Engine::IDetector* m_Detector = nullptr;
    
    App() {
        Engine::Logger::Info("=== RK3588 Video Test Started ===");

        // 1. 实例化检测器
        m_Detector = new Engine::YoloxDetector(640); 

        // 2. 加载模型 (确保 yolox_nano.onnx 在 build 目录下)
        std::string modelPath = "./yolox_s.rknn";
        if (!m_Detector->Init(modelPath)) {
            Engine::Logger::Error("❌ Failed to load model!");
            return;
        }

        // 3. 🔥 修改核心：打开视频文件 (而不是摄像头)
        std::string videoPath = "./test.mp4"; 
        Engine::Logger::Info("Trying to open video: " + videoPath);
        
        cv::VideoCapture cap(videoPath);
        
        if (!cap.isOpened()) {
            Engine::Logger::Error("❌ Cannot open video file: " + videoPath);
            Engine::Logger::Error("Please check if the file exists in the build folder!");
            return;
        }

        Engine::Logger::Info("✅ Video Loaded! Loop running...");

        cv::Mat rawFrame;
        int frameCount = 0;

        while (true) {
            cap >> rawFrame;
            
            // 视频读完了就退出（或者你可以让它循环播放）
            if (rawFrame.empty()) {
                Engine::Logger::Info("End of video stream.");
                break;
            }

            // --- 核心推理 ---
            auto start = std::chrono::high_resolution_clock::now();
            auto objects = m_Detector->Detect(rawFrame, 0.50f);
            auto end = std::chrono::high_resolution_clock::now();
            double elapsed = std::chrono::duration<double, std::milli>(end - start).count();

// --- 1. 打印 FPS (保留你的原逻辑) ---
            std::cout << "\r[FPS: " << (1000.0/elapsed) << "] Detected: " << objects.size() << " objects  " << std::flush;

            // --- 2. 🎨 绘制物体 (这是新的！每一帧都画！) ---
            for (const auto& obj : objects) {
                // 转换类型
                cv::Rect rect((int)obj.box.x, (int)obj.box.y, (int)obj.box.width, (int)obj.box.height);
                
                // 画绿色的框
                cv::rectangle(rawFrame, rect, obj.color, 2);

                // 准备标签文字: "person 88%"
                std::string label = obj.label + " " + std::to_string((int)(obj.confidence * 100)) + "%";

                // 计算文字背景大小
                int baseLine = 0;
                double fontScale = 2;
                int thickness = 2;
                cv::Size labelSize = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, fontScale, thickness, &baseLine);

                // 防止文字跑出屏幕上边界
                int label_y = (int)obj.box.y; 
                if (label_y < labelSize.height) {
                    label_y = (int)obj.box.y + labelSize.height + 5;
                }

                // 画文字背景条 (让字看得更清楚)
                cv::rectangle(rawFrame, 
                    cv::Point((int)obj.box.x, label_y - labelSize.height),
                    cv::Point((int)obj.box.x + labelSize.width, label_y + baseLine),
                    obj.color, -1); 

                // 画白色文字
                cv::putText(rawFrame, label, cv::Point((int)obj.box.x, label_y),
                            cv::FONT_HERSHEY_SIMPLEX, fontScale, cv::Scalar(255, 255, 255), thickness);
            }

            // --- 3. (可选) 保存结果图片 ---
            // 如果你想偶尔保存一张图来看看，保留这个逻辑，但不需要再画一次框了，因为上面已经画在 rawFrame 上了
            if (frameCount % 30 == 0 && !objects.empty()) {
                std::string saveName = "result_" + std::to_string(frameCount) + ".jpg";
                cv::imwrite(saveName, rawFrame);
            }
            
            frameCount++;
        }
        
        cap.release();
    }

    ~App() {
        if (m_Detector) delete m_Detector;
    }
};

Engine::Application* Engine::CreateApplication() {
    return new App();
}