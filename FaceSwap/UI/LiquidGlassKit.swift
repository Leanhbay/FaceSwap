import SwiftUI

/// iOS 26 / 27 Liquid Glass Ambient Background with soft refracting aurora orbs.
struct LiquidGlassBackdrop: View {
    var body: some View {
        ZStack {
            LinearGradient(
                colors: [
                    Color(red: 0.04, green: 0.06, blue: 0.12),
                    Color(red: 0.07, green: 0.08, blue: 0.17),
                    Color(red: 0.04, green: 0.05, blue: 0.10)
                ],
                startPoint: .topLeading,
                endPoint: .bottomTrailing
            )
            Circle()
                .fill(Color(red: 0.18, green: 0.56, blue: 1.0).opacity(0.24))
                .frame(width: 300, height: 300)
                .blur(radius: 85)
                .offset(x: -110, y: -260)
            Circle()
                .fill(Color(red: 0.58, green: 0.28, blue: 0.98).opacity(0.20))
                .frame(width: 280, height: 280)
                .blur(radius: 90)
                .offset(x: 130, y: -60)
            Circle()
                .fill(Color(red: 0.10, green: 0.82, blue: 0.78).opacity(0.14))
                .frame(width: 260, height: 260)
                .blur(radius: 90)
                .offset(x: -80, y: 280)
        }
        .ignoresSafeArea()
    }
}

/// Multi-layered Liquid Glass surface modifier (frosted refraction + specular top-left rim + depth shadow).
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
                                colors: [tint.opacity(0.11), tint.opacity(0.03), Color.clear],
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
                                Color.white.opacity(0.42),
                                Color.white.opacity(0.10),
                                Color.cyan.opacity(0.20)
                            ],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 0.9
                    )
            )
            .shadow(color: Color.black.opacity(0.28), radius: 14, x: 0, y: 8)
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
                                        ? [accent.opacity(0.32), accent.opacity(0.12)]
                                        : [Color.white.opacity(0.08), Color.white.opacity(0.02)],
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
                                ? [Color.white.opacity(0.55), accent.opacity(0.55)]
                                : [Color.white.opacity(0.24), Color.white.opacity(0.06)],
                            startPoint: .topLeading,
                            endPoint: .bottomTrailing
                        ),
                        lineWidth: 0.85
                    )
            )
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
