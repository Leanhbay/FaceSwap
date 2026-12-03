#pragma once
#include <vector>
#include <cmath>
#include <array>

namespace fs_math {

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

struct Similarity2D {
    double a = 1.0;
    double b = 0.0;
    double tx = 0.0;
    double ty = 0.0;
    bool valid = false;
};

/// Adaptive One-Euro Filter (Casiez et al.) for jitter-free landmarks & zero blink/lip-sync lag.
class OneEuroFilter1D {
public:
    OneEuroFilter1D(double minCutoff = 1.2, double beta = 0.015, double dCutoff = 1.0);
    void reset();
    double filter(double value, double dt);

private:
    static double alpha(double cutoff, double dt);
    double minCutoff_;
    double beta_;
    double dCutoff_;
    bool initialized_ = false;
    double prevX_ = 0.0;
    double prevDx_ = 0.0;
};

class OneEuroLandmarkFilter {
public:
    explicit OneEuroLandmarkFilter(size_t pointCount = 5, double minCutoff = 1.4, double beta = 0.02);
    void reset();
    std::vector<Vec2> filter(const std::vector<Vec2>& pts, double dt);

private:
    std::vector<OneEuroFilter1D> filtersX_;
    std::vector<OneEuroFilter1D> filtersY_;
};

/// Exact 2D Umeyama Similarity Transform (no reflection) mapping src -> dst.
Similarity2D computeUmeyama2D(const std::vector<Vec2>& src, const std::vector<Vec2>& dst);

/// Pose-Aware 5-Angle Identity Embedding Interpolation (Gaussian RBF over Yaw/Pitch degrees).
struct PoseEmbedding {
    double yawDeg = 0.0;
    double pitchDeg = 0.0;
    std::vector<float> embedding; // 512-d L2 normalized
};

std::vector<float> interpolatePoseEmbedding(
    const std::vector<PoseEmbedding>& refs,
    double targetYawDeg,
    double targetPitchDeg,
    double sigmaDeg = 22.0
);

} // namespace fs_math
