import SwiftUI

@main
struct FaceSwapApp: App {
    init() {
        // v14.3 Clean: Background keep-alive starts ONLY while rendering video (zero idle battery/audio drain).
        BackgroundRenderManager.shared.requestNotificationPermission()
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
        }
    }
}
