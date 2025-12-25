//
//  Logger.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#pragma once
#include <iostream>
#include <memory>
 
namespace Engine {
    class Logger {
    public:
            static void Init() {
                std::cout << "--- Logger Initialized ---" << std::endl;
            }
            
            static void Info(const char* msg) {
                std::cout << "\033[32m[INFO] " << msg << "\033[0m" << std::endl;
            }

            static void Info(const std::string& msg) {
                Info(msg.c_str());
            }

            static void Error(const std::string& msg) {
                 std::cout << "\033[31m[ERROR] " << msg << "\033[0m" << std::endl;
            }
        };
}
