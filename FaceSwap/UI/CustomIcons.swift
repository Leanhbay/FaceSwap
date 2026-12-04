import SwiftUI

/// 100% custom hand-drawn vector icons using SwiftUI Path (zero external / SF Symbol icons).
enum FSIconKind {
    case create
    case faces
    case tune
    case vault
    case video
    case facePlus
    case swap
    case stop
    case check
    case close
    case reset
    case color
    case shield
    case smile
    case spark
    case hair
    case background
    case save
    case share
    case trash
    case play
    case cube3D
    case camera
}

struct FSIcon: View {
    let kind: FSIconKind
    var size: CGFloat = 16
    var lineWidth: CGFloat = 1.7

    var body: some View {
        FSIconShape(kind: kind)
            .stroke(style: StrokeStyle(lineWidth: lineWidth, lineCap: .round, lineJoin: .round))
            .frame(width: size, height: size)
    }
}

private struct FSIconShape: Shape {
    let kind: FSIconKind

    func path(in rect: CGRect) -> Path {
        let w = rect.width
        let h = rect.height
        var p = Path()

        switch kind {
        case .create:
            p.addRoundedRect(in: CGRect(x: w * 0.12, y: h * 0.18, width: w * 0.76, height: h * 0.64), cornerSize: CGSize(width: w * 0.18, height: h * 0.18))
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.34))
            p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.66))
            p.move(to: CGPoint(x: w * 0.34, y: h * 0.50))
            p.addLine(to: CGPoint(x: w * 0.66, y: h * 0.50))

        case .faces:
            p.addEllipse(in: CGRect(x: w * 0.14, y: h * 0.18, width: w * 0.42, height: h * 0.48))
            p.addArc(center: CGPoint(x: w * 0.35, y: h * 0.90), radius: w * 0.28, startAngle: .degrees(205), endAngle: .degrees(335), clockwise: false)
            p.addEllipse(in: CGRect(x: w * 0.54, y: h * 0.24, width: w * 0.32, height: h * 0.36))
            p.addArc(center: CGPoint(x: w * 0.70, y: h * 0.88), radius: w * 0.22, startAngle: .degrees(215), endAngle: .degrees(325), clockwise: false)

        case .tune:
            let ys: [CGFloat] = [0.25, 0.50, 0.75]
            let xs: [CGFloat] = [0.35, 0.68, 0.42]
            for i in 0..<3 {
                p.move(to: CGPoint(x: w * 0.12, y: h * ys[i]))
                p.addLine(to: CGPoint(x: w * 0.88, y: h * ys[i]))
                p.addEllipse(in: CGRect(x: w * xs[i] - w * 0.08, y: h * ys[i] - h * 0.08, width: w * 0.16, height: h * 0.16))
            }

        case .vault:
            p.addRoundedRect(in: CGRect(x: w * 0.14, y: h * 0.30, width: w * 0.72, height: h * 0.56), cornerSize: CGSize(width: w * 0.16, height: h * 0.16))
            p.move(to: CGPoint(x: w * 0.24, y: h * 0.18))
            p.addLine(to: CGPoint(x: w * 0.76, y: h * 0.18))
            p.move(to: CGPoint(x: w * 0.38, y: h * 0.54))
            p.addLine(to: CGPoint(x: w * 0.62, y: h * 0.54))

        case .video:
            p.addRoundedRect(in: CGRect(x: w * 0.10, y: h * 0.22, width: w * 0.58, height: h * 0.56), cornerSize: CGSize(width: w * 0.14, height: h * 0.14))
            p.move(to: CGPoint(x: w * 0.68, y: h * 0.42))
            p.addLine(to: CGPoint(x: w * 0.90, y: h * 0.30))
            p.addLine(to: CGPoint(x: w * 0.90, y: h * 0.70))
            p.addLine(to: CGPoint(x: w * 0.68, y: h * 0.58))
            p.closeSubpath()

        case .facePlus:
            p.addEllipse(in: CGRect(x: w * 0.18, y: h * 0.16, width: w * 0.52, height: h * 0.56))
            p.move(to: CGPoint(x: w * 0.78, y: h * 0.62))
            p.addLine(to: CGPoint(x: w * 0.78, y: h * 0.90))
            p.move(to: CGPoint(x: w * 0.64, y: h * 0.76))
            p.addLine(to: CGPoint(x: w * 0.92, y: h * 0.76))

        case .swap:
            p.move(to: CGPoint(x: w * 0.18, y: h * 0.36))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.36))
            p.move(to: CGPoint(x: w * 0.66, y: h * 0.20))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.36))
            p.addLine(to: CGPoint(x: w * 0.66, y: h * 0.52))
            p.move(to: CGPoint(x: w * 0.82, y: h * 0.66))
            p.addLine(to: CGPoint(x: w * 0.18, y: h * 0.66))
            p.move(to: CGPoint(x: w * 0.34, y: h * 0.50))
            p.addLine(to: CGPoint(x: w * 0.18, y: h * 0.66))
            p.addLine(to: CGPoint(x: w * 0.34, y: h * 0.82))

        case .stop:
            p.addRoundedRect(in: CGRect(x: w * 0.22, y: h * 0.22, width: w * 0.56, height: h * 0.56), cornerSize: CGSize(width: w * 0.14, height: h * 0.14))

        case .check:
            p.move(to: CGPoint(x: w * 0.20, y: h * 0.54))
            p.addLine(to: CGPoint(x: w * 0.42, y: h * 0.76))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.26))

        case .close:
            p.move(to: CGPoint(x: w * 0.24, y: h * 0.24))
            p.addLine(to: CGPoint(x: w * 0.76, y: h * 0.76))
            p.move(to: CGPoint(x: w * 0.76, y: h * 0.24))
            p.addLine(to: CGPoint(x: w * 0.24, y: h * 0.76))

        case .reset:
            p.addArc(center: CGPoint(x: w * 0.50, y: h * 0.50), radius: w * 0.34, startAngle: .degrees(-60), endAngle: .degrees(230), clockwise: false)
            p.move(to: CGPoint(x: w * 0.20, y: h * 0.24))
            p.addLine(to: CGPoint(x: w * 0.22, y: h * 0.46))
            p.addLine(to: CGPoint(x: w * 0.44, y: h * 0.42))

        case .color:
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.14))
            p.addQuadCurve(to: CGPoint(x: w * 0.80, y: h * 0.62), control: CGPoint(x: w * 0.80, y: h * 0.38))
            p.addArc(center: CGPoint(x: w * 0.50, y: h * 0.62), radius: w * 0.30, startAngle: .degrees(0), endAngle: .degrees(180), clockwise: false)
            p.addQuadCurve(to: CGPoint(x: w * 0.50, y: h * 0.14), control: CGPoint(x: w * 0.20, y: h * 0.38))

        case .shield:
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.12))
            p.addLine(to: CGPoint(x: w * 0.84, y: h * 0.26))
            p.addLine(to: CGPoint(x: w * 0.80, y: h * 0.60))
            p.addQuadCurve(to: CGPoint(x: w * 0.50, y: h * 0.88), control: CGPoint(x: w * 0.70, y: h * 0.80))
            p.addQuadCurve(to: CGPoint(x: w * 0.20, y: h * 0.60), control: CGPoint(x: w * 0.30, y: h * 0.80))
            p.addLine(to: CGPoint(x: w * 0.16, y: h * 0.26))
            p.closeSubpath()

        case .smile:
            p.addEllipse(in: CGRect(x: w * 0.14, y: h * 0.14, width: w * 0.72, height: h * 0.72))
            p.addArc(center: CGPoint(x: w * 0.50, y: h * 0.52), radius: w * 0.20, startAngle: .degrees(20), endAngle: .degrees(160), clockwise: false)

        case .spark:
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.10))
            p.addQuadCurve(to: CGPoint(x: w * 0.90, y: h * 0.50), control: CGPoint(x: w * 0.56, y: h * 0.44))
            p.addQuadCurve(to: CGPoint(x: w * 0.50, y: h * 0.90), control: CGPoint(x: w * 0.56, y: h * 0.56))
            p.addQuadCurve(to: CGPoint(x: w * 0.10, y: h * 0.50), control: CGPoint(x: w * 0.44, y: h * 0.56))
            p.addQuadCurve(to: CGPoint(x: w * 0.50, y: h * 0.10), control: CGPoint(x: w * 0.44, y: h * 0.44))

        case .hair:
            p.move(to: CGPoint(x: w * 0.16, y: h * 0.32))
            p.addCurve(to: CGPoint(x: w * 0.84, y: h * 0.32), control1: CGPoint(x: w * 0.38, y: h * 0.12), control2: CGPoint(x: w * 0.62, y: h * 0.52))
            p.move(to: CGPoint(x: w * 0.16, y: h * 0.66))
            p.addCurve(to: CGPoint(x: w * 0.84, y: h * 0.66), control1: CGPoint(x: w * 0.38, y: h * 0.46), control2: CGPoint(x: w * 0.62, y: h * 0.86))

        case .background:
            p.addArc(center: CGPoint(x: w * 0.52, y: h * 0.50), radius: w * 0.34, startAngle: .degrees(35), endAngle: .degrees(315), clockwise: false)
            p.addArc(center: CGPoint(x: w * 0.66, y: h * 0.42), radius: w * 0.24, startAngle: .degrees(260), endAngle: .degrees(80), clockwise: true)

        case .save:
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.16))
            p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.66))
            p.move(to: CGPoint(x: w * 0.32, y: h * 0.48))
            p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.66))
            p.addLine(to: CGPoint(x: w * 0.68, y: h * 0.48))
            p.move(to: CGPoint(x: w * 0.18, y: h * 0.72))
            p.addLine(to: CGPoint(x: w * 0.18, y: h * 0.84))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.84))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.72))

        case .share:
            p.move(to: CGPoint(x: w * 0.50, y: h * 0.64))
            p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.16))
            p.move(to: CGPoint(x: w * 0.32, y: h * 0.34))
            p.addLine(to: CGPoint(x: w * 0.50, y: h * 0.16))
            p.addLine(to: CGPoint(x: w * 0.68, y: h * 0.34))
            p.move(to: CGPoint(x: w * 0.18, y: h * 0.68))
            p.addLine(to: CGPoint(x: w * 0.18, y: h * 0.84))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.84))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.68))

        case .trash:
            p.move(to: CGPoint(x: w * 0.18, y: h * 0.28))
            p.addLine(to: CGPoint(x: w * 0.82, y: h * 0.28))
            p.move(to: CGPoint(x: w * 0.36, y: h * 0.16))
            p.addLine(to: CGPoint(x: w * 0.64, y: h * 0.16))
            p.addRoundedRect(in: CGRect(x: w * 0.26, y: h * 0.28, width: w * 0.48, height: h * 0.56), cornerSize: CGSize(width: w * 0.08, height: h * 0.08))

        case .cube3D:
            let top = CGPoint(x: w * 0.50, y: h * 0.12)
            let leftT = CGPoint(x: w * 0.16, y: h * 0.30)
            let rightT = CGPoint(x: w * 0.84, y: h * 0.30)
            let mid = CGPoint(x: w * 0.50, y: h * 0.48)
            let leftB = CGPoint(x: w * 0.16, y: h * 0.70)
            let rightB = CGPoint(x: w * 0.84, y: h * 0.70)
            let bot = CGPoint(x: w * 0.50, y: h * 0.88)
            p.move(to: top); p.addLine(to: rightT); p.addLine(to: rightB); p.addLine(to: bot); p.addLine(to: leftB); p.addLine(to: leftT); p.closeSubpath()
            p.move(to: leftT); p.addLine(to: mid); p.addLine(to: rightT)
            p.move(to: mid); p.addLine(to: bot)

        case .camera:
            p.addRoundedRect(in: CGRect(x: w * 0.10, y: h * 0.28, width: w * 0.80, height: h * 0.56), cornerSize: CGSize(width: w * 0.14, height: h * 0.14))
            p.move(to: CGPoint(x: w * 0.34, y: h * 0.28))
            p.addLine(to: CGPoint(x: w * 0.40, y: h * 0.16))
            p.addLine(to: CGPoint(x: w * 0.60, y: h * 0.16))
            p.addLine(to: CGPoint(x: w * 0.66, y: h * 0.28))
            p.addEllipse(in: CGRect(x: w * 0.34, y: h * 0.40, width: w * 0.32, height: w * 0.32))

        case .play:
            p.move(to: CGPoint(x: w * 0.30, y: h * 0.20))
            p.addLine(to: CGPoint(x: w * 0.80, y: h * 0.50))
            p.addLine(to: CGPoint(x: w * 0.30, y: h * 0.80))
            p.closeSubpath()
        }
        return p
    }
}
