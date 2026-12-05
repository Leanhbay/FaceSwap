import SwiftUI

/// v14.3 Liquid Glass Pro Backdrop: GPU-lightweight specular radial aurora (zero heavy Gaussian blur passes!).
struct LiquidGlassBackdrop: View {
    var body: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.035, green: 0.050, blue: 0.105),
                    Color(red: 0.055, green: 0.068, blue: 0.145),
                    Color(red: 0.030, green: 0.040, blue: 0.085)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            RadialGradient(
                colors: [Color(red: 0.14, green: 0.62, blue: 1.0).opacity(0.22), Color.clear],
                center: UnitPoint(x: 0.12, y: 0.08),
                startRadius: 10,
                endRadius: 340
            )
            RadialGradient(
                colors: [Color(red: 0.52, green: 0.30, blue: 0.98).opacity(0.16), Color.clear],
                center: UnitPoint(x: 0.92, y: 0.36),
                startRadius: 10,
                endRadius: 320
            )
            RadialGradient(
                colors: [Color(red: 0.08, green: 0.85, blue: 0.76).opacity(0.12), Color.clear],
                center: UnitPoint(x: 0.22, y: 0.88),
                startRadius: 10,
                endRadius: 300
            )
        }
        .ignoresSafeArea()
    }
}

/// Multi-layered Liquid Glass surface (frosted refraction + crisp specular hairline rim + soft elevation).
struct LiquidGlassCardModifier: ViewModifier {
    var cornerRadius: CGFloat = 20
    var tint: Color = .white

    func body(content: Content) -> some View {
        content
            .background(
                ZStack {
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .fill(.ultraThinMaterial)
                    RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                        .fill(
                            LinearGradient(
                                colors: [
                                    tint.opacity(0.10),
                                    tint.opacity(0.03),
                                    Color.black.opacity(0.08)
                                ],
                                startPoint: .topLeading,
                                endPoint: .bottomTrailing
                            )
                        )
                }
            )
            .clipShape(RoundedRectangle(cornerRadius: cornerRadius, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: cornerRadius, style: .continuous)
                    .stroke(
                        LinearGradient(
                            colors: [
                                Color.white.opacity(0.38),
                                Color.white.opacity(0.09),
                                Color.cyan.opacity(0.18)
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 0.8
                    )
            )
            .shadow(color: Color.black.opacity(0.24), radius: 12, x: 0, y: 6)
    }
}

struct LiquidGlassPillModifier: ViewModifier {
    var isActive: Bool = false
    var accent: Color = .cyan

    func body(content: Content) -> some View {
        content
            .background(
                Capsule()
                    .fill(.ultraThinMaterial)
                    .overlay(
                        Capsule()
                            .fill(
                                LinearGradient(
                                    colors: isActive
                                        ? [accent.opacity(0.38), accent.opacity(0.16)]
                                        : [Color.white.opacity(0.07), Color.white.opacity(0.02)],
                                    startPoint: .topLeading,
                                    endPoint: .bottomTrailing
                                )
                            )
                    )
            )
            .overlay(
                Capsule()
                    .stroke(
                        LinearGradient(
                            colors: isActive
                                ? [Color.white.opacity(0.58), accent.opacity(0.60)]
                                : [Color.white.opacity(0.20), Color.white.opacity(0.06)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 0.8
                    )
            )
    }
}

/// Tactile spring scale button style for crisp iOS Liquid Glass responsiveness.
struct LiquidGlassPressStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .scaleEffect(configuration.isPressed ? 0.97 : 1.0)
            .opacity(configuration.isPressed ? 0.90 : 1.0)
            .animation(.spring(response: 0.22, dampingFraction: 0.78), value: configuration.isPressed)
    }
}

/// Luminous liquid-glow progress bar for real-time video/photo swap rendering.
struct GlassProgressBar: View {
    let value: Double
    var accent: Color = .cyan

    var body: some View {
        GeometryReader { geo in
            let clamped = min(max(value, 0), 1)
            ZStack(alignment: .leading) {
                Capsule()
                    .fill(Color.white.opacity(0.10))
                Capsule()
                    .fill(
                        LinearGradient(
                            colors: [accent, Color(red: 0.28, green: 0.92, blue: 0.86)],
                            startPoint: .leading,
                            endPoint: .trailing
                        )
                    )
                    .frame(width: max(8, geo.size.width * CGFloat(clamped)))
                    .shadow(color: accent.opacity(0.55), radius: 5, x: 0, y: 0)
            }
        }
        .frame(height: 6)
    }
}

extension View {
    func liquidGlassCard(cornerRadius: CGFloat = 20, tint: Color = .white) -> some View {
        modifier(LiquidGlassCardModifier(cornerRadius: cornerRadius, tint: tint))
    }

    func liquidGlassPill(isActive: Bool = false, accent: Color = .cyan) -> some View {
        modifier(LiquidGlassPillModifier(isActive: isActive, accent: accent))
    }
}
