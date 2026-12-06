import SwiftUI

extension Notification.Name {
    static let fsColabDeepLink = Notification.Name("com.leanhbay.faceswap.colabDeepLink")
}

@main
struct FaceSwapApp: App {
    var body: some Scene {
        WindowGroup {
            RootView()
                .preferredColorScheme(.dark)
                .onOpenURL { url in
                    NotificationCenter.default.post(name: .fsColabDeepLink, object: url)
                }
        }
    }
}
