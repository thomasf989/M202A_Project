// RoomLocate Core ML inference. All pixel coordinates supplied to PnP use the original JPEG grid.
#import <CoreML/CoreML.h>
#include <opencv2/opencv.hpp>

static MLModel *roomModel(NSString *name) {
    NSURL *url = [NSBundle.mainBundle URLForResource:name withExtension:@"mlmodelc" subdirectory:@"Room/Models"];
    NSError *error = nil;
    MLModelConfiguration *config = [MLModelConfiguration new];
    MLModel *model = url ? [MLModel modelWithContentsOfURL:url configuration:config error:&error] : nil;
    if (!model) CV_Error(cv::Error::StsError, "Missing or incompatible RoomLocate model");
    return model;
}

static MLMultiArray *tensor(const cv::Mat &mat, NSArray<NSNumber *> *shape) {
    MLMultiArray *array = [[MLMultiArray alloc] initWithShape:shape dataType:MLMultiArrayDataTypeFloat32 error:nil];
    if (!array || !mat.isContinuous() || array.count != mat.total()) CV_Error(cv::Error::StsError,"Invalid input tensor");
    memcpy(array.dataPointer, mat.ptr<float>(), mat.total()*sizeof(float));
    return array;
}

static id<MLFeatureProvider> predict(MLModel *model, NSDictionary *inputs) {
    NSError *error = nil;
    MLDictionaryFeatureProvider *provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inputs error:&error];
    id<MLFeatureProvider> output = provider ? [model predictionFromFeatures:provider error:&error] : nil;
    if (!output) CV_Error(cv::Error::StsError, error.localizedDescription.UTF8String ?: "Core ML prediction failed");
    return output;
}

static cv::Mat matrix(id<MLFeatureProvider> output, NSString *key, int rows, int cols) {
    MLMultiArray *a = [output featureValueForName:key].multiArrayValue;
    if (!a || a.count != rows*cols) CV_Error(cv::Error::StsError, "Invalid prediction shape");
    cv::Mat result(rows,cols,CV_32F);
    for (int i=0;i<rows*cols;i++) result.ptr<float>()[i]=[a objectAtIndexedSubscript:i].floatValue;
    return result;
}

static void extractLearned(MLModel *model, const cv::Mat &encoded, NSInteger turns,
                           std::vector<cv::KeyPoint> &keys, cv::Mat &desc, cv::Mat &normalized) {
    cv::Mat rgb;
    const cv::Mat sensor = cv::imdecode(encoded,cv::IMREAD_COLOR);
    cv::Mat upright = sensor;
    if (turns == 1) cv::rotate(sensor,upright,cv::ROTATE_90_CLOCKWISE);
    if (turns == 2) cv::rotate(sensor,upright,cv::ROTATE_180);
    if (turns == 3) cv::rotate(sensor,upright,cv::ROTATE_90_COUNTERCLOCKWISE);
    // Match an undistorted central view to the robot's level reference images.
    const int w = std::min(upright.cols,upright.rows*4/3);
    const int h = std::min(upright.rows,upright.cols*3/4);
    const cv::Rect crop((upright.cols-w)/2,(upright.rows-h)/2,w,h);
    cv::resize(upright(crop),rgb,{512,384});
    cv::cvtColor(rgb,rgb,cv::COLOR_BGR2RGB);
    rgb.convertTo(rgb,CV_32F,1./255);
    cv::Mat channels(3,512*384,CV_32F);
    std::vector<cv::Mat> planes;
    for (int c=0;c<3;c++) planes.push_back(channels.row(c).reshape(1,384));
    cv::split(rgb,planes);
    auto out=predict(model,@{@"rgb":tensor(channels,@[@1,@3,@384,@512])});
    desc=matrix(out,@"desc",256,128);
    normalized=matrix(out,@"xy",256,2);
    for (int i=0;i<256;i++) {
        float *v=normalized.ptr<float>(i);
        float x=crop.x+(v[0]+.5f)*crop.width/512.f-.5f;
        float y=crop.y+(v[1]+.5f)*crop.height/384.f-.5f;
        cv::Point2f pixel(x,y);
        if (turns==1) pixel={y,sensor.rows-1-x};
        if (turns==2) pixel={sensor.cols-1-x,sensor.rows-1-y};
        if (turns==3) pixel={sensor.cols-1-y,x};
        keys.emplace_back(pixel,1.f);
        v[0]=(v[0]-256)/256;
        v[1]=(v[1]-192)/256;
    }
}

static std::vector<cv::DMatch> learnedPairs(MLModel *model, const cv::Mat &q, const cv::Mat &qxy,
                                            const cv::Mat &r, const cv::Mat &rxy) {
    auto out=predict(model,@{@"qdesc":tensor(q,@[@1,@256,@128]),@"qxy":tensor(qxy,@[@1,@256,@2]),
                             @"rdesc":tensor(r,@[@1,@256,@128]),@"rxy":tensor(rxy,@[@1,@256,@2])});
    cv::Mat scores=matrix(out,@"scores",256,256);
    std::vector<cv::DMatch> matches;
    for (int i=0;i<scores.rows;i++) {
        cv::Point best, reverse;
        double value;
        cv::minMaxLoc(scores.row(i),nullptr,&value,nullptr,&best);
        if (value < std::log(.1)) continue;
        cv::minMaxLoc(scores.col(best.x),nullptr,nullptr,nullptr,&reverse);
        if (reverse.y==i) matches.emplace_back(i,best.x,-value);
    }
    return matches;
}
