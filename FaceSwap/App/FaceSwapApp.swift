import SwiftUI

@main
struct FaceSwapApp: App {
    init() {
        BackgroundRenderManager.shared.enablePersistentBackgroundKeepAlive()
    }

    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
        }
    }
}
