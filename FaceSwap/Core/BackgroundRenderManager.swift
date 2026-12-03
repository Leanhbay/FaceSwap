import Foundation
import UIKit
import AVFoundation
import UserNotifications

/// Keeps FaceSwap Pro alive in background during long renders (up to 5 min) using
/// UIBackgroundTask + silent AVAudioEngine keep-alive session + completion local notification.
final class BackgroundRenderManager {
    static let shared = BackgroundRenderManager()

    private var bgTaskID: UIBackgroundTaskIdentifier = .invalid
    private var audioEngine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?
    private var isActive = false

    private init() {}

    func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    func beginBackgroundWork(keepAliveAudio: Bool) {
        DispatchQueue.main.async {
            guard !self.isActive else { return }
            self.isActive = true

            self.bgTaskID = UIApplication.shared.beginBackgroundTask(withName: "FaceSwapProRender") { [weak self] in
                self?.endBackgroundTaskOnly()
            }

            if keepAliveAudio {
                self.startSilentAudioKeepAlive()
            }
        }
    }

    func endBackgroundWork(notifySuccess: Bool = false) {
        DispatchQueue.main.async {
            guard self.isActive else { return }
            self.isActive = false
            self.stopSilentAudioKeepAlive()
            self.endBackgroundTaskOnly()

            if notifySuccess && UIApplication.shared.applicationState != .active {
                self.sendCompletionNotification()
            }
        }
    }

    private func endBackgroundTaskOnly() {
        if bgTaskID != .invalid {
            UIApplication.shared.endBackgroundTask(bgTaskID)
            bgTaskID = .invalid
        }
    }

    private func startSilentAudioKeepAlive() {
        do {
            let session = AVAudioSession.sharedInstance()
            try session.setCategory(.playback, mode: .default, options: [.mixWithOthers])
            try session.setActive(true)

            let engine = AVAudioEngine()
            let player = AVAudioPlayerNode()
            engine.attach(player)

            guard let format = AVAudioFormat(standardFormatWithSampleRate: 8000, channels: 1),
                  let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: 8000) else { return }
            buffer.frameLength = 8000
            if let ch = buffer.floatChannelData?[0] {
                for i in 0..<8000 { ch[i] = 0.0 }
            }

            engine.connect(player, to: engine.mainMixerNode, format: format)
            engine.mainMixerNode.outputVolume = 0.0
            try engine.start()
            player.scheduleBuffer(buffer, at: nil, options: .loops, completionHandler: nil)
            player.play()

            self.audioEngine = engine
            self.playerNode = player
        } catch {
            // Best-effort keep-alive; UIBackgroundTask still runs
        }
    }

    private func stopSilentAudioKeepAlive() {
        playerNode?.stop()
        audioEngine?.stop()
        playerNode = nil
        audioEngine = nil
        try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
    }

    private func sendCompletionNotification() {
        let content = UNMutableNotificationContent()
        content.title = "FaceSwap Pro"
        content.body = "Đã hoán đổi xong video và lưu vào Kho!"
        content.sound = .default
        let req = UNNotificationRequest(identifier: UUID().uuidString, content: content, trigger: nil)
        UNUserNotificationCenter.current().add(req, withCompletionHandler: nil)
    }
}
