#include "core/motion_detector.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace MotionTracking {
namespace Core {

// Constructor
MotionDetector::MotionDetector(MotionDetectionAlgorithm algorithm)
    : algorithm_(algorithm)
    , initialized_(false)
    , frameCount_(0)
    , motionThreshold_(25.0)
    , nextTrackId_(0)
{
}

// Destructor
MotionDetector::~MotionDetector() {
    resetBackground();
}

// Initialize detector
bool MotionDetector::initialize(const cv::Size& frameSize) {
    frameSize_ = frameSize;
    
    if (!initializeBackgroundSubtractor()) {
        std::cerr << "Failed to initialize background subtractor" << std::endl;
        return false;
    }
    
    initialized_ = true;
    std::cout << "Motion detector initialized with frame size: " 
              << frameSize_.width << "x" << frameSize_.height << std::endl;
    
    return true;
}

// Initialize background subtractor
bool MotionDetector::initializeBackgroundSubtractor() {
    switch (bgParams_.method) {
        case BackgroundSubtractionMethod::MOG2:
            // Create MOG2 background subtractor
            // Mixture of Gaussians: P(x) = Σᵢ wᵢ·N(x; μᵢ, σᵢ²)
            mog2_ = cv::createBackgroundSubtractorMOG2(
                bgParams_.history,
                bgParams_.varThreshold,
                bgParams_.detectShadows
            );
            mog2_->setNMixtures(bgParams_.nmixtures);
            mog2_->setBackgroundRatio(bgParams_.backgroundRatio);
            break;
            
        case BackgroundSubtractionMethod::KNN:
            // K-Nearest Neighbors background subtractor
            knn_ = cv::createBackgroundSubtractorKNN(
                bgParams_.history,
                bgParams_.varThreshold,
                bgParams_.detectShadows
            );
            break;
            
        default:
            // Use MOG2 as default
            mog2_ = cv::createBackgroundSubtractorMOG2();
            break;
    }
    
    return true;
}

// Detect motion in frame
bool MotionDetector::detectMotion(const cv::Mat& frame, MotionDetectionResult& result) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    result.frameNumber = frameCount_++;
    
    switch (algorithm_) {
        case MotionDetectionAlgorithm::BACKGROUND_SUBTRACTION:
        {
            // Get foreground mask
            if (!getForegroundMask(frame, result.foregroundMask)) {
                return false;
            }
            
            // Clean up mask
            cv::Mat cleanedMask;
            morphologicalCleanup(result.foregroundMask, cleanedMask);
            result.foregroundMask = cleanedMask;
            
            // Detect blobs
            detectBlobs(result.foregroundMask, result.blobs);
            
            break;
        }
        
        case MotionDetectionAlgorithm::TEMPORAL_DIFFERENCING:
        {
            if (!previousFrame_.empty()) {
                // Frame difference: D(x,y) = |I₂(x,y) - I₁(x,y)|
                frameDifference(previousFrame_, frame, result.foregroundMask);
                
                // Clean and detect blobs
                cv::Mat cleanedMask;
                morphologicalCleanup(result.foregroundMask, cleanedMask);
                result.foregroundMask = cleanedMask;
                detectBlobs(result.foregroundMask, result.blobs);
            }
            break;
        }
        
        case MotionDetectionAlgorithm::OPTICAL_FLOW:
        {
            if (!previousFrame_.empty()) {
                // Compute optical flow magnitude
                computeFlowMagnitude(previousFrame_, frame, result.motionMagnitude);
                
                // Threshold magnitude to get mask
                cv::threshold(result.motionMagnitude, result.foregroundMask, 
                            motionThreshold_, 255, cv::THRESH_BINARY);
                result.foregroundMask.convertTo(result.foregroundMask, CV_8U);
                
                // Detect blobs
                detectBlobs(result.foregroundMask, result.blobs);
            }
            break;
        }
        
        case MotionDetectionAlgorithm::HYBRID:
        {
            // Combine background subtraction and frame differencing
            cv::Mat bgMask, diffMask;
            
            getForegroundMask(frame, bgMask);
            
            if (!previousFrame_.empty()) {
                frameDifference(previousFrame_, frame, diffMask);
                
                // Combine masks using bitwise AND
                cv::bitwise_and(bgMask, diffMask, result.foregroundMask);
            } else {
                result.foregroundMask = bgMask;
            }
            
            // Clean and detect blobs
            cv::Mat cleanedMask;
            morphologicalCleanup(result.foregroundMask, cleanedMask);
            result.foregroundMask = cleanedMask;
            detectBlobs(result.foregroundMask, result.blobs);
            
            break;
        }
    }
    
    // Track blobs across frames
    if (!previousBlobs_.empty()) {
        trackBlobs(previousBlobs_, result.blobs);
    }
    
    // Update previous state
    frame.copyTo(previousFrame_);
    result.foregroundMask.copyTo(previousMask_);
    previousBlobs_ = result.blobs;
    
    // Compute motion metrics
    result.motionDetected = !result.blobs.empty();
    
    if (result.motionDetected) {
        // Compute motion score based on blob areas
        double totalArea = 0.0;
        cv::Point2f weightedCenter(0, 0);
        
        for (const auto& blob : result.blobs) {
            totalArea += blob.area;
            weightedCenter.x += blob.centroid.x * blob.area;
            weightedCenter.y += blob.centroid.y * blob.area;
        }
        
        double frameArea = frame.rows * frame.cols;
        result.motionScore = std::min(totalArea / frameArea, 1.0);
        
        if (totalArea > 0) {
            result.motionCenter.x = weightedCenter.x / totalArea;
            result.motionCenter.y = weightedCenter.y / totalArea;
        }
    }
    
    auto endTime = std::chrono::high_resolution_clock::now();
    result.processingTime = std::chrono::duration_cast<std::chrono::microseconds>(
        endTime - startTime
    );
    
    return true;
}

// Update background model
bool MotionDetector::updateBackground(const cv::Mat& frame, double learningRate) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    double lr = (learningRate < 0) ? bgParams_.learningRate : learningRate;
    
    cv::Mat temp;
    
    switch (bgParams_.method) {
        case BackgroundSubtractionMethod::MOG2:
            if (mog2_) {
                // MOG2 Update equations:
                // wᵢ(t) = (1-α)wᵢ(t-1) + α·Mᵢ(t)
                // μᵢ(t) = (1-ρ)μᵢ(t-1) + ρ·xₜ
                // σᵢ²(t) = (1-ρ)σᵢ²(t-1) + ρ·(xₜ-μᵢ)²
                mog2_->apply(frame, temp, lr);
                return true;
            }
            break;
            
        case BackgroundSubtractionMethod::KNN:
            if (knn_) {
                knn_->apply(frame, temp, lr);
                return true;
            }
            break;
            
        default:
            break;
    }
    
    return false;
}

// Get foreground mask
bool MotionDetector::getForegroundMask(const cv::Mat& frame, cv::Mat& mask) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    switch (bgParams_.method) {
        case BackgroundSubtractionMethod::MOG2:
            if (mog2_) {
                mog2_->apply(frame, mask, bgParams_.learningRate);
                return true;
            }
            break;
            
        case BackgroundSubtractionMethod::KNN:
            if (knn_) {
                knn_->apply(frame, mask, bgParams_.learningRate);
                return true;
            }
            break;
            
        case BackgroundSubtractionMethod::FRAME_DIFF:
            if (!previousFrame_.empty()) {
                return frameDifference(previousFrame_, frame, mask);
            }
            break;
            
        default:
            break;
    }
    
    return false;
}

// Detect blobs in mask
bool MotionDetector::detectBlobs(const cv::Mat& mask,
                                std::vector<MotionBlob>& blobs,
                                double minArea,
                                double maxArea) {
    if (mask.empty()) {
        return false;
    }
    
    blobs.clear();
    
    // Find contours
    // Connected components analysis
    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::Vec4i> hierarchy;
    
    cv::findContours(mask.clone(), contours, hierarchy, 
                    cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    
    // Process each contour
    for (size_t i = 0; i < contours.size(); i++) {
        double area = cv::contourArea(contours[i]);
        
        // Filter by area
        if (area < minArea || area > maxArea) {
            continue;
        }
        
        MotionBlob blob;
        blob.contour = contours[i];
        blob.area = area;
        blob.perimeter = cv::arcLength(contours[i], true);
        blob.boundingBox = cv::boundingRect(contours[i]);
        
        // Compute features
        computeBlobFeatures(blob, mask);
        
        blobs.push_back(blob);
    }
    
    return true;
}

// Compute blob features
void MotionDetector::computeBlobFeatures(MotionBlob& blob, const cv::Mat& mask) {
    // Compute moments
    // M_pq = ΣΣ x^p y^q I(x,y)
    blob.moments = cv::moments(blob.contour, false);
    
    // Compute centroid
    // x̄ = M₁₀/M₀₀, ȳ = M₀₁/M₀₀
    blob.centroid = computeCentroid(blob.moments);
    
    // Compute circularity
    // C = 4π·Area/Perimeter²
    blob.circularity = computeCircularity(blob.contour);
    
    // Compute aspect ratio
    // AR = width/height
    if (blob.boundingBox.height > 0) {
        blob.aspectRatio = static_cast<double>(blob.boundingBox.width) / 
                          blob.boundingBox.height;
    }
    
    // Compute extent
    // Extent = Area/BoundingBoxArea
    double boxArea = blob.boundingBox.width * blob.boundingBox.height;
    if (boxArea > 0) {
        blob.extent = blob.area / boxArea;
    }
    
    // Compute solidity
    // Solidity = Area/ConvexHullArea
    std::vector<cv::Point> hull;
    cv::convexHull(blob.contour, hull);
    double hullArea = cv::contourArea(hull);
    if (hullArea > 0) {
        blob.solidity = blob.area / hullArea;
    }
    
    // Initialize tracking properties
    blob.confidence = 1.0;
    blob.age = 0;
}

// Compute motion statistics
void MotionDetector::computeMotionStatistics(const MotionDetectionResult& result,
                                            MotionStatistics& stats) {
    stats = MotionStatistics();
    
    if (result.foregroundMask.empty()) {
        return;
    }
    
    // Count motion pixels
    int motionPixels = cv::countNonZero(result.foregroundMask);
    int totalPixels = result.foregroundMask.rows * result.foregroundMask.cols;
    
    stats.numBlobs = result.blobs.size();
    stats.totalMotionArea = motionPixels;
    stats.motionDensity = static_cast<double>(motionPixels) / totalPixels;
    
    // Compute motion magnitude statistics
    if (!result.motionMagnitude.empty()) {
        cv::Scalar meanScalar, stddevScalar;
        cv::meanStdDev(result.motionMagnitude, meanScalar, stddevScalar);
        
        stats.averageMotion = meanScalar[0];
        stats.motionVariance = stddevScalar[0] * stddevScalar[0];
        
        double minVal, maxVal;
        cv::minMaxLoc(result.motionMagnitude, &minVal, &maxVal);
        stats.maxMotion = maxVal;
    }
    
    // Compute entropy of motion distribution
    stats.motionEntropy = computeEntropy(result.foregroundMask);
    
    // Compute dominant direction from blobs
    if (!result.blobs.empty()) {
        cv::Point2f sumVelocity(0, 0);
        double totalWeight = 0;
        
        for (const auto& blob : result.blobs) {
            double weight = blob.area;
            sumVelocity.x += blob.velocity.x * weight;
            sumVelocity.y += blob.velocity.y * weight;
            totalWeight += weight;
        }
        
        if (totalWeight > 0) {
            stats.dominantDirection.x = sumVelocity.x / totalWeight;
            stats.dominantDirection.y = sumVelocity.y / totalWeight;
            
            // Compute confidence based on variance
            double variance = 0;
            for (const auto& blob : result.blobs) {
                double dx = blob.velocity.x - stats.dominantDirection.x;
                double dy = blob.velocity.y - stats.dominantDirection.y;
                variance += (dx*dx + dy*dy) * blob.area;
            }
            variance /= totalWeight;
            
            // Convert variance to confidence (inverse relationship)
            stats.directionConfidence = 1.0 / (1.0 + variance);
        }
    }
}

// Frame differencing
bool MotionDetector::frameDifference(const cv::Mat& prevFrame,
                                    const cv::Mat& currFrame,
                                    cv::Mat& diffMask,
                                    double threshold) {
    if (!validateFrame(prevFrame) || !validateFrame(currFrame)) {
        return false;
    }
    
    cv::Mat prevGray, currGray;
    
    // Convert to grayscale
    if (prevFrame.channels() == 3) {
        cv::cvtColor(prevFrame, prevGray, cv::COLOR_BGR2GRAY);
    } else {
        prevGray = prevFrame;
    }
    
    if (currFrame.channels() == 3) {
        cv::cvtColor(currFrame, currGray, cv::COLOR_BGR2GRAY);
    } else {
        currGray = currFrame;
    }
    
    // Compute absolute difference
    // D(x,y) = |I₂(x,y) - I₁(x,y)|
    cv::Mat diff;
    cv::absdiff(prevGray, currGray, diff);
    
    // Threshold to get binary mask
    // M(x,y) = 1 if D(x,y) > T, else 0
    cv::threshold(diff, diffMask, threshold, 255, cv::THRESH_BINARY);
    
    return true;
}

// Three-frame differencing
bool MotionDetector::threeFrameDifference(const cv::Mat& frame1,
                                         const cv::Mat& frame2,
                                         const cv::Mat& frame3,
                                         cv::Mat& motionMask,
                                         double threshold) {
    if (!validateFrame(frame1) || !validateFrame(frame2) || !validateFrame(frame3)) {
        return false;
    }
    
    cv::Mat diff1, diff2;
    
    // First difference: D₁ = |I(t) - I(t-1)|
    frameDifference(frame1, frame2, diff1, threshold);
    
    // Second difference: D₂ = |I(t+1) - I(t)|
    frameDifference(frame2, frame3, diff2, threshold);
    
    // Combine using AND operation
    // M = D₁ AND D₂
    cv::bitwise_and(diff1, diff2, motionMask);
    
    return true;
}

// Morphological cleanup
void MotionDetector::morphologicalCleanup(const cv::Mat& mask,
                                         cv::Mat& cleaned,
                                         int kernelSize) {
    // Create structuring element
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE,
        cv::Size(kernelSize, kernelSize)
    );
    
    // Opening: removes small noise
    // (A ⊖ B) ⊕ B
    cv::Mat opened;
    cv::morphologyEx(mask, opened, cv::MORPH_OPEN, kernel);
    
    // Closing: fills small holes
    // (A ⊕ B) ⊖ B
    cv::morphologyEx(opened, cleaned, cv::MORPH_CLOSE, kernel);
}

// Track blobs across frames
void MotionDetector::trackBlobs(const std::vector<MotionBlob>& previousBlobs,
                               std::vector<MotionBlob>& currentBlobs,
                               double maxDistance) {
    if (previousBlobs.empty() || currentBlobs.empty()) {
        // Assign new IDs to all current blobs
        for (auto& blob : currentBlobs) {
            blob.trackId = nextTrackId_++;
            blob.age = 1;
        }
        return;
    }
    
    // Build cost matrix
    // C[i,j] = ||centroidᵢ - centroidⱼ||²
    std::vector<std::vector<double>> costMatrix(previousBlobs.size(),
                                               std::vector<double>(currentBlobs.size()));
    
    for (size_t i = 0; i < previousBlobs.size(); i++) {
        for (size_t j = 0; j < currentBlobs.size(); j++) {
            costMatrix[i][j] = computeBlobDistance(previousBlobs[i], currentBlobs[j]);
        }
    }
    
    // Simple greedy assignment (for full Hungarian, use external library)
    std::vector<bool> assignedPrev(previousBlobs.size(), false);
    std::vector<bool> assignedCurr(currentBlobs.size(), false);
    
    // Find best matches
    for (size_t iter = 0; iter < std::min(previousBlobs.size(), currentBlobs.size()); iter++) {
        double minCost = maxDistance * maxDistance;
        int bestPrev = -1, bestCurr = -1;
        
        // Find minimum cost assignment
        for (size_t i = 0; i < previousBlobs.size(); i++) {
            if (assignedPrev[i]) continue;
            
            for (size_t j = 0; j < currentBlobs.size(); j++) {
                if (assignedCurr[j]) continue;
                
                if (costMatrix[i][j] < minCost) {
                    minCost = costMatrix[i][j];
                    bestPrev = i;
                    bestCurr = j;
                }
            }
        }
        
        if (bestPrev >= 0 && bestCurr >= 0) {
            // Assign track ID and compute velocity
            currentBlobs[bestCurr].trackId = previousBlobs[bestPrev].trackId;
            currentBlobs[bestCurr].age = previousBlobs[bestPrev].age + 1;
            
            // Velocity: v = (current_pos - prev_pos)
            currentBlobs[bestCurr].velocity.x = 
                currentBlobs[bestCurr].centroid.x - previousBlobs[bestPrev].centroid.x;
            currentBlobs[bestCurr].velocity.y = 
                currentBlobs[bestCurr].centroid.y - previousBlobs[bestPrev].centroid.y;
            
            // Speed: ||v|| = √(vx² + vy²)
            currentBlobs[bestCurr].speed = std::sqrt(
                currentBlobs[bestCurr].velocity.x * currentBlobs[bestCurr].velocity.x +
                currentBlobs[bestCurr].velocity.y * currentBlobs[bestCurr].velocity.y
            );
            
            // Direction: θ = atan2(vy, vx)
            currentBlobs[bestCurr].direction = std::atan2(
                currentBlobs[bestCurr].velocity.y,
                currentBlobs[bestCurr].velocity.x
            );
            
            assignedPrev[bestPrev] = true;
            assignedCurr[bestCurr] = true;
        } else {
            break;
        }
    }
    
    // Assign new IDs to unmatched blobs
    for (size_t j = 0; j < currentBlobs.size(); j++) {
        if (!assignedCurr[j]) {
            currentBlobs[j].trackId = nextTrackId_++;
            currentBlobs[j].age = 1;
        }
    }
}

// Compute optical flow magnitude
bool MotionDetector::computeFlowMagnitude(const cv::Mat& prevFrame,
                                         const cv::Mat& currFrame,
                                         cv::Mat& magnitude) {
    if (!validateFrame(prevFrame) || !validateFrame(currFrame)) {
        return false;
    }
    
    cv::Mat prevGray, currGray;
    
    if (prevFrame.channels() == 3) {
        cv::cvtColor(prevFrame, prevGray, cv::COLOR_BGR2GRAY);
    } else {
        prevGray = prevFrame;
    }
    
    if (currFrame.channels() == 3) {
        cv::cvtColor(currFrame, currGray, cv::COLOR_BGR2GRAY);
    } else {
        currGray = currFrame;
    }
    
    // Compute dense optical flow (Farneback)
    cv::Mat flow;
    cv::calcOpticalFlowFarneback(prevGray, currGray, flow, 0.5, 3, 15, 3, 5, 1.2, 0);
    
    // Split flow into x and y components
    std::vector<cv::Mat> flowChannels(2);
    cv::split(flow, flowChannels);
    
    // Compute magnitude: M(x,y) = √(u² + v²)
    cv::Mat flowX2, flowY2;
    cv::multiply(flowChannels[0], flowChannels[0], flowX2);
    cv::multiply(flowChannels[1], flowChannels[1], flowY2);
    cv::sqrt(flowX2 + flowY2, magnitude);
    
    return true;
}

// Compute Motion Energy Image
void MotionDetector::computeMotionEnergyImage(const std::vector<cv::Mat>& frames,
                                             cv::Mat& mei) {
    if (frames.empty()) {
        return;
    }
    
    // Initialize MEI
    // MEI: E(x,y) = Σₜ D(x,y,t)
    mei = cv::Mat::zeros(frames[0].size(), CV_32F);
    
    for (size_t i = 1; i < frames.size(); i++) {
        cv::Mat diff;
        frameDifference(frames[i-1], frames[i], diff);
        
        cv::Mat diffFloat;
        diff.convertTo(diffFloat, CV_32F);
        
        cv::add(mei, diffFloat, mei);
    }
    
    // Normalize
    cv::normalize(mei, mei, 0, 255, cv::NORM_MINMAX);
    mei.convertTo(mei, CV_8U);
}

// Compute Motion History Image
void MotionDetector::computeMotionHistoryImage(const std::vector<cv::Mat>& frames,
                                              cv::Mat& mhi,
                                              double duration) {
    if (frames.empty()) {
        return;
    }
    
    // Initialize MHI
    mhi = cv::Mat::zeros(frames[0].size(), CV_32F);
    
    for (size_t i = 1; i < frames.size(); i++) {
        cv::Mat diff;
        frameDifference(frames[i-1], frames[i], diff);
        
        // Update MHI
        // H(x,y,t) = τ if D(x,y,t) = 1
        //            max(0, H(x,y,t-1)-1) otherwise
        for (int y = 0; y < mhi.rows; y++) {
            for (int x = 0; x < mhi.cols; x++) {
                if (diff.at<uchar>(y, x) > 0) {
                    mhi.at<float>(y, x) = static_cast<float>(i);
                } else {
                    mhi.at<float>(y, x) = std::max(0.0f, mhi.at<float>(y, x) - 1.0f);
                }
            }
        }
    }
    
    // Normalize
    cv::normalize(mhi, mhi, 0, 255, cv::NORM_MINMAX);
    mhi.convertTo(mhi, CV_8U);
}

// Adaptive thresholding
bool MotionDetector::adaptiveThreshold(const cv::Mat& magnitude,
                                      cv::Mat& mask,
                                      int adaptiveMethod) {
    if (magnitude.empty()) {
        return false;
    }
    
    // Convert to 8-bit if necessary
    cv::Mat mag8;
    if (magnitude.type() != CV_8U) {
        magnitude.convertTo(mag8, CV_8U);
    } else {
        mag8 = magnitude;
    }
    
    // Apply adaptive threshold
    // T(x,y) = μ_local(x,y) - C
    cv::adaptiveThreshold(mag8, mask, 255, adaptiveMethod, 
                         cv::THRESH_BINARY, 11, 2);
    
    return true;
}

// Visualize motion detection
void MotionDetector::visualizeMotion(const cv::Mat& frame,
                                    const MotionDetectionResult& result,
                                    cv::Mat& visualization,
                                    bool drawContours,
                                    bool drawCentroids,
                                    bool drawBoundingBoxes) {
    frame.copyTo(visualization);
    
    // Draw blobs
    for (const auto& blob : result.blobs) {
        // Draw contour
        if (drawContours) {
            std::vector<std::vector<cv::Point>> contours = {blob.contour};
            cv::drawContours(visualization, contours, 0, cv::Scalar(0, 255, 0), 2);
        }
        
        // Draw bounding box
        if (drawBoundingBoxes) {
            cv::rectangle(visualization, blob.boundingBox, cv::Scalar(255, 0, 0), 2);
            
            // Draw track ID
            if (blob.trackId >= 0) {
                std::string label = "ID:" + std::to_string(blob.trackId);
                cv::putText(visualization, label, 
                           cv::Point(blob.boundingBox.x, blob.boundingBox.y - 5),
                           cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 2);
            }
        }
        
        // Draw centroid
        if (drawCentroids) {
            cv::circle(visualization, blob.centroid, 5, cv::Scalar(0, 0, 255), -1);
            
            // Draw velocity vector
            if (blob.speed > 0.5) {
                cv::Point2f endPoint = blob.centroid + blob.velocity * 3.0f;
                cv::arrowedLine(visualization, blob.centroid, endPoint, 
                              cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.3);
            }
        }
    }
    
    // Draw motion center
    if (result.motionDetected) {
        cv::circle(visualization, result.motionCenter, 10, 
                  cv::Scalar(0, 255, 255), 2);
    }
}

// Compute centroid from moments
cv::Point2f MotionDetector::computeCentroid(const cv::Moments& m) const {
    cv::Point2f centroid;
    
    // Centroid: (x̄, ȳ) = (M₁₀/M₀₀, M₀₁/M₀₀)
    if (m.m00 > 0) {
        centroid.x = static_cast<float>(m.m10 / m.m00);
        centroid.y = static_cast<float>(m.m01 / m.m00);
    }
    
    return centroid;
}

// Compute blob distance
double MotionDetector::computeBlobDistance(const MotionBlob& blob1, 
                                          const MotionBlob& blob2) const {
    // Euclidean distance: d = √((x₁-x₂)² + (y₁-y₂)²)
    double dx = blob1.centroid.x - blob2.centroid.x;
    double dy = blob1.centroid.y - blob2.centroid.y;
    return std::sqrt(dx*dx + dy*dy);
}

// Compute circularity
double MotionDetector::computeCircularity(const std::vector<cv::Point>& contour) const {
    double area = cv::contourArea(contour);
    double perimeter = cv::arcLength(contour, true);
    
    if (perimeter > 0) {
        // Circularity: C = 4π·A/P²
        return (4.0 * CV_PI * area) / (perimeter * perimeter);
    }
    
    return 0.0;
}

// Compute entropy
double MotionDetector::computeEntropy(const cv::Mat& image) const {
    if (image.empty()) {
        return 0.0;
    }
    
    // Compute histogram
    int histSize = 256;
    float range[] = {0, 256};
    const float* histRange = {range};
    
    cv::Mat hist;
    cv::calcHist(&image, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);
    
    // Normalize to probability distribution
    hist /= image.total();
    
    // Compute Shannon entropy
    // H = -Σᵢ p(i)log₂p(i)
    double entropy = 0.0;
    
    for (int i = 0; i < histSize; i++) {
        float p = hist.at<float>(i);
        if (p > 0) {
            entropy -= p * std::log2(p);
        }
    }
    
    return entropy;
}

// Validate frame
bool MotionDetector::validateFrame(const cv::Mat& frame) const {
    return !frame.empty() && frame.cols > 0 && frame.rows > 0;
}

// Set background parameters
void MotionDetector::setBackgroundParams(const BackgroundSubtractionParams& params) {
    bgParams_ = params;
    
    // Reinitialize background subtractor with new parameters
    if (initialized_) {
        initializeBackgroundSubtractor();
    }
}

// Get background model
bool MotionDetector::getBackgroundModel(cv::Mat& background) {
    switch (bgParams_.method) {
        case BackgroundSubtractionMethod::MOG2:
            if (mog2_) {
                mog2_->getBackgroundImage(background);
                return true;
            }
            break;
            
        case BackgroundSubtractionMethod::KNN:
            if (knn_) {
                knn_->getBackgroundImage(background);
                return true;
            }
            break;
            
        default:
            break;
    }
    
    return false;
}

// Reset background
void MotionDetector::resetBackground() {
    previousFrame_.release();
    previousMask_.release();
    previousBlobs_.clear();
    frameCount_ = 0;
    nextTrackId_ = 0;
    trackAges_.clear();
    
    // Reinitialize background subtractor
    if (initialized_) {
        initializeBackgroundSubtractor();
    }
}

// Set motion threshold
void MotionDetector::setMotionThreshold(double threshold) {
    motionThreshold_ = threshold;
}

// Set shadow detection
void MotionDetector::setShadowDetection(bool enable) {
    bgParams_.detectShadows = enable;
    
    if (mog2_) {
        mog2_->setDetectShadows(enable);
    }
    if (knn_) {
        knn_->setDetectShadows(enable);
    }
}

// Get algorithm
MotionDetectionAlgorithm MotionDetector::getAlgorithm() const {
    return algorithm_;
}

// Set algorithm
void MotionDetector::setAlgorithm(MotionDetectionAlgorithm algorithm) {
    algorithm_ = algorithm;
}

// Is initialized
bool MotionDetector::isInitialized() const {
    return initialized_;
}

} // namespace Core
} // namespace MotionTracking
