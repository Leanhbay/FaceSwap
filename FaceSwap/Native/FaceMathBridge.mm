#import "FaceMathBridge.h"
#import "FaceMathCore.hpp"
#import <UIKit/UIKit.h>

@implementation FSOneEuroFilterBridge {
    fs_math::OneEuroLandmarkFilter *_filter;
}

- (instancetype)initWithPointCount:(NSInteger)pointCount minCutoff:(double)minCutoff beta:(double)beta {
    self = [super init];
    if (self) {
        _filter = new fs_math::OneEuroLandmarkFilter((size_t)MAX(1, pointCount), minCutoff, beta);
    }
    return self;
}

- (void)dealloc {
    delete _filter;
}

- (void)reset {
    if (_filter) _filter->reset();
}

- (NSArray<NSValue *> *)filterPoints:(NSArray<NSValue *> *)points dt:(double)dt {
    std::vector<fs_math::Vec2> inPts;
    inPts.reserve(points.count);
    for (NSValue *val in points) {
        CGPoint p = [val CGPointValue];
        inPts.push_back({(double)p.x, (double)p.y});
    }
    std::vector<fs_math::Vec2> outPts = _filter->filter(inPts, dt);
    NSMutableArray<NSValue *> *result = [NSMutableArray arrayWithCapacity:outPts.size()];
    for (const auto &p : outPts) {
        [result addObject:[NSValue valueWithCGPoint:CGPointMake(p.x, p.y)]];
    }
    return result;
}

@end

@implementation FSPoseIdentityBlender

+ (NSArray<NSNumber *> *)interpolateEmbeddings:(NSArray<NSArray<NSNumber *> *> *)embeddings
                                       yawsDeg:(NSArray<NSNumber *> *)yawsDeg
                                     pitchesDeg:(NSArray<NSNumber *> *)pitchesDeg
                                  targetYawDeg:(double)targetYawDeg
                                targetPitchDeg:(double)targetPitchDeg {
    NSUInteger count = MIN(embeddings.count, MIN(yawsDeg.count, pitchesDeg.count));
    if (count == 0) return @[];

    std::vector<fs_math::PoseEmbedding> refs;
    refs.reserve(count);
    for (NSUInteger i = 0; i < count; ++i) {
        fs_math::PoseEmbedding pe;
        pe.yawDeg = [yawsDeg[i] doubleValue];
        pe.pitchDeg = [pitchesDeg[i] doubleValue];
        NSArray<NSNumber *> *arr = embeddings[i];
        pe.embedding.reserve(arr.count);
        for (NSNumber *num in arr) {
            pe.embedding.push_back([num floatValue]);
        }
        refs.push_back(std::move(pe));
    }

    std::vector<float> blended = fs_math::interpolatePoseEmbedding(refs, targetYawDeg, targetPitchDeg, 28.0);
    NSMutableArray<NSNumber *> *out = [NSMutableArray arrayWithCapacity:blended.size()];
    for (float v : blended) {
        [out addObject:@(v)];
    }
    return out;
}

@end

@implementation FSSafeObjC
+ (BOOL)tryBlock:(void (^)(void))block {
    @try {
        if (block) { block(); }
        return YES;
    } @catch (NSException *exception) {
        return NO;
    }
}
@end
