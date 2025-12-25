//
//  EntryPoint.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#pragma once
#include "Application.h"
#include "Logger.h"

extern Engine::Application* Engine::CreateApplication();

int main(int argc, char** argv) {
    
    // 1. 初始化日志
    Engine::Logger::Init();
    
    // 2. 创建 App (调用了 Sandbox 里的函数)
    auto app = Engine::CreateApplication();
    
    // 3. 运行
    app->Run();
    
    // 4. 清理
    delete app;
    
    return 0;
}
