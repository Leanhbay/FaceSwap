import Foundation
import UIKit
import AVFoundation
import UserNotifications

/// Keeps FaceSwap Pro alive AND running ALL pipeline steps cleanly in the background:
/// - Tracks thread-safe `isInBackground` so Metal/CoreImage/CoreML seamlessly switch from GPU -> CPU
///   the exact millisecond the user swipes out (avoiding iOS `BackgroundExecutionNotPermitted` GPU crashes!)
/// - Uses UIBackgroundTask + inaudible AVAudioEngine keep-alive with interruption auto-resume
/// - Sends a local notification when the background video render finishes
final class BackgroundRenderManager {
    static let shared = BackgroundRenderManager()

    private let stateLock = NSLock()
    private var _isInBackground: Bool = false

    /// Thread-safe background state read by VideoPipeline, MetalFaceProcessor, and Core ML wrappers.
    var isInBackground: Bool {
        stateLock.lock()
        let v = _isInBackground
        stateLock.unlock()
        return v
    }

    private var bgTaskID: UIBackgroundTaskIdentifier = .invalid
    private var audioEngine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?
    private var isActive = false
    private var keepAliveRequested = false

    private init() {
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleDidEnterBackground),
            name: UIApplication.didEnterBackgroundNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleWillEnterForeground),
            name: UIApplication.willEnterForegroundNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleAudioInterruption(_:)),
            name: AVAudioSession.interruptionNotification, object: nil
        )
    }

    @objc private func handleDidEnterBackground() {
        stateLock.lock()
        _isInBackground = true
        stateLock.unlock()
        if isActive && keepAliveRequested && audioEngine?.isRunning != true {
            startSilentAudioKeepAlive()
        }
    }

    @objc private func handleWillEnterForeground() {
        stateLock.lock()
        _isInBackground = false
        stateLock.unlock()
    }

    @objc private func handleAudioInterruption(_ notification: Notification) {
        guard isActive && keepAliveRequested,
              let info = notification.userInfo,
              let typeVal = info[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeVal) else { return }
        if type == .ended {
            startSilentAudioKeepAlive()
        }
    }

    func requestNotificationPermission() {
        UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
    }

    func beginBackgroundWork(keepAliveAudio: Bool) {
        DispatchQueue.main.async {
            self.stateLock.lock()
            self._isInBackground = (UIApplication.shared.applicationState == .background)
            self.stateLock.unlock()

            guard !self.isActive else { return }
            self.isActive = true
            self.keepAliveRequested = keepAliveAudio
            UIApplication.shared.isIdleTimerDisabled = true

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
            self.keepAliveRequested = false
            UIApplication.shared.isIdleTimerDisabled = false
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
                // Ultra-low inaudible dither (1e-5) keeps iOS mediaserverd keep-alive active indefinitely
                for i in 0..<8000 { ch[i] = (i & 1 == 0) ? 1e-5 : -1e-5 }
            }

            engine.connect(player, to: engine.mainMixerNode, format: format)
            engine.mainMixerNode.outputVolume = 0.001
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
