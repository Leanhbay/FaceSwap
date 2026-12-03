#include "FaceMathCore.hpp"
#include <algorithm>

namespace fs_math {

static constexpr double kPi = 3.14159265358979323846;

OneEuroFilter1D::OneEuroFilter1D(double minCutoff, double beta, double dCutoff)
    : minCutoff_(minCutoff), beta_(beta), dCutoff_(dCutoff) {}

void OneEuroFilter1D::reset() {
    initialized_ = false;
    prevX_ = 0.0;
    prevDx_ = 0.0;
}

double OneEuroFilter1D::alpha(double cutoff, double dt) {
    const double tau = 1.0 / (2.0 * kPi * std::max(cutoff, 1e-4));
    return 1.0 / (1.0 + tau / std::max(dt, 1e-4));
}

double OneEuroFilter1D::filter(double value, double dt) {
    if (!initialized_) {
        initialized_ = true;
        prevX_ = value;
        prevDx_ = 0.0;
        return value;
    }
    const double safeDt = std::max(dt, 1e-3);
    const double dx = (value - prevX_) / safeDt;
    const double aD = alpha(dCutoff_, safeDt);
    const double edx = aD * dx + (1.0 - aD) * prevDx_;
    const double cutoff = minCutoff_ + beta_ * std::abs(edx);
    const double aX = alpha(cutoff, safeDt);
    const double filtered = aX * value + (1.0 - aX) * prevX_;
    prevX_ = filtered;
    prevDx_ = edx;
    return filtered;
}

OneEuroLandmarkFilter::OneEuroLandmarkFilter(size_t pointCount, double minCutoff, double beta) {
    filtersX_.reserve(pointCount);
    filtersY_.reserve(pointCount);
    for (size_t i = 0; i < pointCount; ++i) {
        filtersX_.emplace_back(minCutoff, beta, 1.0);
        filtersY_.emplace_back(minCutoff, beta, 1.0);
    }
}

void OneEuroLandmarkFilter::reset() {
    for (auto& f : filtersX_) f.reset();
    for (auto& f : filtersY_) f.reset();
}

std::vector<Vec2> OneEuroLandmarkFilter::filter(const std::vector<Vec2>& pts, double dt) {
    const size_t n = std::min(pts.size(), filtersX_.size());
    std::vector<Vec2> out(pts.size());
    for (size_t i = 0; i < n; ++i) {
        out[i].x = filtersX_[i].filter(pts[i].x, dt);
        out[i].y = filtersY_[i].filter(pts[i].y, dt);
    }
    for (size_t i = n; i < pts.size(); ++i) {
        out[i] = pts[i];
    }
    return out;
}

Similarity2D computeUmeyama2D(const std::vector<Vec2>& src, const std::vector<Vec2>& dst) {
    Similarity2D res;
    if (src.size() != dst.size() || src.size() < 2) return res;
    const double n = static_cast<double>(src.size());
    double sx = 0.0, sy = 0.0, dx = 0.0, dy = 0.0;
    for (size_t i = 0; i < src.size(); ++i) {
        sx += src[i].x; sy += src[i].y;
        dx += dst[i].x; dy += dst[i].y;
    }
    sx /= n; sy /= n; dx /= n; dy /= n;

    double numA = 0.0, numB = 0.0, den = 0.0;
    for (size_t i = 0; i < src.size(); ++i) {
        const double px = src[i].x - sx;
        const double py = src[i].y - sy;
        const double qx = dst[i].x - dx;
        const double qy = dst[i].y - dy;
        numA += px * qx + py * qy;
        numB += px * qy - py * qx;
        den += px * px + py * py;
    }
    if (den < 1e-9) return res;

    res.a = numA / den;
    res.b = numB / den;
    res.tx = dx - (res.a * sx - res.b * sy);
    res.ty = dy - (res.b * sx + res.a * sy);
    const double scale = std::sqrt(res.a * res.a + res.b * res.b);
    res.valid = std::isfinite(scale) && scale > 1e-4 && scale < 1e4;
    return res;
}

std::vector<float> interpolatePoseEmbedding(
    const std::vector<PoseEmbedding>& refs,
    double targetYawDeg,
    double targetPitchDeg,
    double sigmaDeg
) {
    if (refs.empty()) return {};
    if (refs.size() == 1) return refs[0].embedding;

    const size_t dim = refs[0].embedding.size();
    std::vector<float> blended(dim, 0.0f);
    const double invTwoSigmaSq = 1.0 / (2.0 * std::max(sigmaDeg, 5.0) * std::max(sigmaDeg, 5.0));

    double totalW = 0.0;
    std::vector<double> weights(refs.size(), 0.0);
    for (size_t i = 0; i < refs.size(); ++i) {
        const double dy = targetYawDeg - refs[i].yawDeg;
        const double dp = targetPitchDeg - refs[i].pitchDeg;
        const double distSq = dy * dy + dp * dp;
        const double w = std::exp(-distSq * invTwoSigmaSq) + 0.05; // small floor keeps identity anchored
        weights[i] = w;
        totalW += w;
    }

    if (totalW <= 1e-9) return refs[0].embedding;

    for (size_t i = 0; i < refs.size(); ++i) {
        if (refs[i].embedding.size() != dim) continue;
        const float wf = static_cast<float>(weights[i] / totalW);
        for (size_t d = 0; d < dim; ++d) {
            blended[d] += refs[i].embedding[d] * wf;
        }
    }

    double normSq = 0.0;
    for (float v : blended) normSq += static_cast<double>(v) * static_cast<double>(v);
    const float invNorm = normSq > 1e-12 ? static_cast<float>(1.0 / std::sqrt(normSq)) : 1.0f;
    for (float& v : blended) v *= invNorm;
    return blended;
}

} // namespace fs_math
