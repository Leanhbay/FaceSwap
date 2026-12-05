#import <Foundation/Foundation.h>
#import <CoreGraphics/CoreGraphics.h>

NS_ASSUME_NONNULL_BEGIN

@interface FSOneEuroFilterBridge : NSObject
- (instancetype)initWithPointCount:(NSInteger)pointCount minCutoff:(double)minCutoff beta:(double)beta;
- (void)reset;
- (NSArray<NSValue *> *)filterPoints:(NSArray<NSValue *> *)points dt:(double)dt;
@end

@interface FSPoseIdentityBlender : NSObject
+ (NSArray<NSNumber *> *)interpolateEmbeddings:(NSArray<NSArray<NSNumber *> *> *)embeddings
                                       yawsDeg:(NSArray<NSNumber *> *)yawsDeg
                                     pitchesDeg:(NSArray<NSNumber *> *)pitchesDeg
                                  targetYawDeg:(double)targetYawDeg
                                targetPitchDeg:(double)targetPitchDeg;
@end

@interface FSSafeObjC : NSObject
+ (BOOL)tryBlock:(void (^)(void))block;
@end

NS_ASSUME_NONNULL_END
