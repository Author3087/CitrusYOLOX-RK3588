//
//  Application.h
//  CitrusYOLOX
//
//  Created by Wang on 2025/12/15.
//

#pragma once

namespace Engine {

    class Application {
    public:
        Application();
        virtual ~Application();

        void Run();
    };

    Application* CreateApplication();
}
