cmake_minimum_required(VERSION 3.10)
project(CitrusYOLOX)

# 1. 设置 C++ 标准
set(CMAKE_CXX_STANDARD 17)

# 2. 寻找 OpenCV
find_package(OpenCV REQUIRED)

# 3. 设置 RKNN SDK 路径 (指向你下载的 rknpu2 目录)
# ⚠️ 注意：这里假设你把 rknpu2 克隆到了 ~/Code/rknpu2
set(RKNN_API_ROOT "$ENV{HOME}/Code/rknpu2/runtime/RK3588/Linux/librknn_api")

# 4. 包含头文件目录 (OpenCV + RKNN)
include_directories(
    ${OpenCV_INCLUDE_DIRS}
    ${RKNN_API_ROOT}/include
)

# 5. 搜集源码文件 (排除 build 目录)
file(GLOB_RECURSE SOURCES 
    "App/*.cpp" "App/*.c"
    "Core/*.cpp" "Core/*.c"
    "Engine/*.cpp" "Engine/*.c"
    "Platform/*.cpp" "Platform/*.c"
)

# 6. 🔥关键步骤：先生成可执行文件！
add_executable(CitrusYOLOX_Run ${SOURCES})

# 7. 🔥关键步骤：然后再链接库！
# 注意：OpenCV, RKNN(rknnrt), pthread, dl 都要链进去
target_link_libraries(CitrusYOLOX_Run 
    ${OpenCV_LIBS}
    ${RKNN_API_ROOT}/aarch64/librknnrt.so
    pthread
    dl
)