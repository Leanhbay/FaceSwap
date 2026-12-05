import Foundation
import Darwin
import UIKit
import AVFoundation
import MediaPlayer
import UserNotifications

/// Keeps FaceSwap Pro alive in background with:
/// 1. A PINNED live-updating progress bar on Lock Screen, Notification Center, Control Center & Dynamic Island
///    (via MPNowPlayingInfoCenter + active AVAudioSession — works on unsigned/TrollStore/SideStore IPAs!)
/// 2. A pinned live-updating Notification Center banner (`faceswap.bg.progress`)
/// 3. Thread-safe `isInBackground` flag so Metal/CoreImage/CoreML switch seamlessly GPU -> CPU in background.
final class BackgroundRenderManager {
    static let shared = BackgroundRenderManager()

    private let stateLock = NSLock()
    private var _isInBackground: Bool = false
    /// v14.1 Bulletproof: Readers-Writer GPU gate. Multiple foreground GPU/ANE/Vision ops run concurrently
    /// under rdlock; `willResignActive` acquires wrlock briefly to drain in-flight GPU work before iOS revokes GPU!
    private let gpuRWLock: UnsafeMutablePointer<pthread_rwlock_t>

    var isInBackground: Bool {
        stateLock.lock()
        let v = _isInBackground
        stateLock.unlock()
        return v
    }

    /// Runs `gpu` safely while foregrounded (protected against mid-op background revocation) or `cpu` when in background.
    func runWithGPUCheck<T>(gpu: () throws -> T, cpu: () throws -> T) rethrows -> T {
        pthread_rwlock_rdlock(gpuRWLock)
        if isInBackground {
            pthread_rwlock_unlock(gpuRWLock)
            return try cpu()
        }
        defer { pthread_rwlock_unlock(gpuRWLock) }
        return try gpu()
    }

    private var bgTaskID: UIBackgroundTaskIdentifier = .invalid
    private var bgRenewTimer: Timer?
    private var audioEngine: AVAudioEngine?
    private var playerNode: AVAudioPlayerNode?
    private var isActive = false
    private var persistentAlwaysOn = false
    private var keepAliveRequested = true
    private var lastNotifiedBucket: Int = -1
    private var lastFraction: Double = 0
    private var lastCurrentFrame: Int = 0
    private var lastTotalFrames: Int = 1
    private var lastETA: Double? = nil
    private let progressNotifID = "faceswap.bg.progress"
    private var hasPostedNotification = false

    private init() {
        gpuRWLock = UnsafeMutablePointer<pthread_rwlock_t>.allocate(capacity: 1)
        gpuRWLock.initialize(to: pthread_rwlock_t())
        pthread_rwlock_init(gpuRWLock, nil)
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleWillResignActive),
            name: UIApplication.willResignActiveNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleDidEnterBackground),
            name: UIApplication.didEnterBackgroundNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleWillEnterForeground),
            name: UIApplication.willEnterForegroundNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleDidBecomeActive),
            name: UIApplication.didBecomeActiveNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleAudioInterruption(_:)),
            name: AVAudioSession.interruptionNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleAudioRouteOrConfigChange),
            name: AVAudioSession.routeChangeNotification, object: nil
        )
        NotificationCenter.default.addObserver(
            self, selector: #selector(handleAudioRouteOrConfigChange),
            name: .AVAudioEngineConfigurationChange, object: nil
        )
    }

    /// Keeps FaceSwap Pro permanently alive in background (safe CPU mode + silent audio + auto-renewing BGTask).
    func enablePersistentBackgroundKeepAlive() {
        DispatchQueue.main.async {
            self.persistentAlwaysOn = true
            self.keepAliveRequested = true
            self.startSilentAudioKeepAlive()
            self.startBackgroundTaskRenewal()
        }
    }

    @objc private func handleWillResignActive() {
        // Flip GPU -> CPU immediately when swiping to App Switcher / Lock Screen so iOS NEVER kills Metal!
        stateLock.lock()
        _isInBackground = true
        stateLock.unlock()
        // Drain any in-flight foreground Metal / CoreML / Vision GPU op before iOS revokes GPU access.
        pthread_rwlock_wrlock(gpuRWLock)
        pthread_rwlock_unlock(gpuRWLock)
        if persistentAlwaysOn || isActive {
            if audioEngine?.isRunning != true { startSilentAudioKeepAlive() }
            renewBackgroundTask()
        }
    }

    @objc private func handleDidEnterBackground() {
        stateLock.lock()
        _isInBackground = true
        stateLock.unlock()
        if persistentAlwaysOn || isActive {
            if audioEngine?.isRunning != true {
                startSilentAudioKeepAlive()
            }
            renewBackgroundTask()
        }
        if isActive {
            updateNowPlayingBar(fraction: lastFraction, current: lastCurrentFrame, total: lastTotalFrames, eta: lastETA)
            postOrUpdatePinnedBanner(fraction: lastFraction, current: lastCurrentFrame, total: lastTotalFrames, eta: lastETA, force: true)
        }
    }

    @objc private func handleWillEnterForeground() {
        guard hasPostedNotification else { return }
        hasPostedNotification = false
        FSSafeObjC.execute { UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: [self.progressNotifID]) }
    }

    @objc private func handleDidBecomeActive() {
        stateLock.lock()
        _isInBackground = false
        stateLock.unlock()
        if persistentAlwaysOn && audioEngine?.isRunning != true {
            startSilentAudioKeepAlive()
        }
    }

    @objc private func handleAudioInterruption(_ notification: Notification) {
        guard (persistentAlwaysOn || isActive),
              let info = notification.userInfo,
              let typeVal = info[AVAudioSessionInterruptionTypeKey] as? UInt,
              let type = AVAudioSession.InterruptionType(rawValue: typeVal) else { return }
        if type == .ended {
            startSilentAudioKeepAlive()
        }
    }

    @objc private func handleAudioRouteOrConfigChange() {
        guard persistentAlwaysOn || isActive else { return }
        if audioEngine?.isRunning != true {
            startSilentAudioKeepAlive()
        }
    }

    private func startBackgroundTaskRenewal() {
        bgRenewTimer?.invalidate()
        renewBackgroundTask()
        bgRenewTimer = Timer.scheduledTimer(withTimeInterval: 20.0, repeats: true) { [weak self] _ in
            guard let self, (self.persistentAlwaysOn || self.isActive) else { return }
            self.renewBackgroundTask()
            if self.audioEngine?.isRunning != true {
                self.startSilentAudioKeepAlive()
            }
        }
    }

    private func renewBackgroundTask() {
        let oldID = bgTaskID
        bgTaskID = UIApplication.shared.beginBackgroundTask(withName: "FaceSwapProKeepAlive") { [weak self] in
            self?.endBackgroundTaskOnly()
        }
        if oldID != .invalid {
            UIApplication.shared.endBackgroundTask(oldID)
        }
    }

    func requestNotificationPermission() {
        guard Bundle.main.bundleIdentifier != nil else { return }
        DispatchQueue.main.async {
            guard UIApplication.shared.applicationState == .active else { return }
            FSSafeObjC.execute {
                UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound, .badge]) { _, _ in }
            }
        }
    }

    func beginBackgroundWork(keepAliveAudio: Bool) {
        DispatchQueue.main.async {
            self.stateLock.lock()
            self._isInBackground = (UIApplication.shared.applicationState == .background)
            self.stateLock.unlock()

            guard !self.isActive else { return }
            self.isActive = true
            self.keepAliveRequested = keepAliveAudio
            self.lastNotifiedBucket = -1
            self.lastFraction = 0
            self.lastCurrentFrame = 0
            self.lastTotalFrames = 1
            self.lastETA = nil
            UIApplication.shared.isIdleTimerDisabled = true

            // v14.1: Always end any prior bgTaskID before opening a new one (prevents iOS 30s watchdog kill!).
            self.renewBackgroundTask()

            if keepAliveAudio {
                self.startSilentAudioKeepAlive()
                self.configureRemoteCommandPlaceholder()
                self.updateNowPlayingBar(fraction: 0, current: 0, total: 100, eta: nil)
            }
        }
    }

    /// Updates the pinned Lock Screen / Dynamic Island progress bar & Notification Center banner in real time.
    func updateProgress(fraction: Double, currentFrame: Int, totalFrames: Int, etaSeconds: Double?) {
        DispatchQueue.main.async {
            guard self.isActive else { return }
            self.lastFraction = fraction
            self.lastCurrentFrame = currentFrame
            self.lastTotalFrames = max(1, totalFrames)
            self.lastETA = etaSeconds

            if self.keepAliveRequested {
                self.updateNowPlayingBar(fraction: fraction, current: currentFrame, total: max(1, totalFrames), eta: etaSeconds)
            }
            if UIApplication.shared.applicationState != .active {
                self.postOrUpdatePinnedBanner(fraction: fraction, current: currentFrame, total: max(1, totalFrames), eta: etaSeconds, force: false)
            }
        }
    }

    func endBackgroundWork(notifySuccess: Bool = false) {
        DispatchQueue.main.async {
            guard self.isActive else { return }
            self.isActive = false
            UIApplication.shared.isIdleTimerDisabled = false
            self.clearNowPlayingBar()
            if !self.persistentAlwaysOn {
                self.keepAliveRequested = false
                self.stopSilentAudioKeepAlive()
                self.bgRenewTimer?.invalidate()
                self.bgRenewTimer = nil
                self.endBackgroundTaskOnly()
            }
            if self.hasPostedNotification {
                self.hasPostedNotification = false
                FSSafeObjC.execute { UNUserNotificationCenter.current().removeDeliveredNotifications(withIdentifiers: [self.progressNotifID]) }
            }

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

    private func configureRemoteCommandPlaceholder() {
        let rc = MPRemoteCommandCenter.shared()
        rc.playCommand.isEnabled = true
        rc.pauseCommand.isEnabled = false
        rc.nextTrackCommand.isEnabled = false
        rc.previousTrackCommand.isEnabled = false
    }

    private func updateNowPlayingBar(fraction: Double, current: Int, total: Int, eta: Double?) {
        let pct = Int((min(max(fraction, 0), 1) * 100).rounded())
        var subtitle = "Khung \(current)/\(total)"
        if let eta, eta > 1 {
            let mins = Int(eta) / 60
            let secs = Int(eta) % 60
            subtitle += mins > 0 ? " · Còn ~\(mins)p\(secs)s" : " · Còn ~\(secs)s"
        }

        var info: [String: Any] = [
            MPMediaItemPropertyTitle: "FaceSwap Pro · Đang ghép \(pct)%",
            MPMediaItemPropertyArtist: subtitle,
            MPMediaItemPropertyAlbumTitle: "Đang xử lý chạy nền",
            MPMediaItemPropertyPlaybackDuration: Double(max(1, total)),
            MPNowPlayingInfoPropertyElapsedPlaybackTime: Double(min(current, max(1, total))),
            MPNowPlayingInfoPropertyPlaybackRate: 1.0
        ]
        if let icon = Self.appIconImage() {
            info[MPMediaItemPropertyArtwork] = MPMediaItemArtwork(boundsSize: icon.size) { _ in icon }
        }
        MPNowPlayingInfoCenter.default().nowPlayingInfo = info
    }

    private func clearNowPlayingBar() {
        MPNowPlayingInfoCenter.default().nowPlayingInfo = nil
    }

    private func postOrUpdatePinnedBanner(fraction: Double, current: Int, total: Int, eta: Double?, force: Bool) {
        let pct = Int((min(max(fraction, 0), 1) * 100).rounded())
        let bucket = pct / 10
        guard force || bucket > lastNotifiedBucket else { return }
        lastNotifiedBucket = bucket

        let filled = max(0, min(10, pct / 10))
        let bar = String(repeating: "█", count: filled) + String(repeating: "░", count: 10 - filled)
        var body = "\(bar) \(pct)% (\(current)/\(total) khung)"
        if let eta, eta > 1 {
            let mins = Int(eta) / 60, secs = Int(eta) % 60
            body += mins > 0 ? " · Còn ~\(mins)p\(secs)s" : " · Còn ~\(secs)s"
        }

        let content = UNMutableNotificationContent()
        content.title = "FaceSwap Pro · Đang chạy nền"
        content.body = body
        content.sound = nil // silent in-place update so it never spams alert sound
        if #available(iOS 15.0, *) {
            content.interruptionLevel = .timeSensitive
        }

        let req = UNNotificationRequest(identifier: progressNotifID, content: content, trigger: nil)
        if FSSafeObjC.execute({ UNUserNotificationCenter.current().add(req, withCompletionHandler: nil) }) {
            hasPostedNotification = true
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
            // Best-effort keep-alive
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
        content.title = "FaceSwap Pro · Hoàn tất 100%"
        content.body = "Đã hoán đổi xong video và lưu vào Kho!"
        content.sound = .default
        if #available(iOS 15.0, *) {
            content.interruptionLevel = .timeSensitive
        }
        let req = UNNotificationRequest(identifier: "faceswap.bg.done", content: content, trigger: nil)
        FSSafeObjC.execute { UNUserNotificationCenter.current().add(req, withCompletionHandler: nil) }
    }

    private static func appIconImage() -> UIImage? {
        if let icons = Bundle.main.infoDictionary?["CFBundleIcons"] as? [String: Any],
           let primary = icons["CFBundlePrimaryIcon"] as? [String: Any],
           let files = primary["CFBundleIconFiles"] as? [String],
           let last = files.last,
           let img = UIImage(named: last) {
            return img
        }
        return nil
    }
}
