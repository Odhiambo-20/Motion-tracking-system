#include "core/frame_processor.h"
#include <iostream>
#include <cmath>
#include <algorithm>

namespace MotionTracking {
namespace Core {

// Constructor
FrameProcessor::FrameProcessor()
    : frameCounter_(0)
{
    // Initialize HOG descriptor
    hog_ = cv::HOGDescriptor::create();
    
    // Initialize SIFT detector
    sift_ = cv::SIFT::create();
    
    // Initialize ORB detector
    orb_ = cv::ORB::create();
}

// Destructor
FrameProcessor::~FrameProcessor() {
    reset();
}

// Process complete frame
bool FrameProcessor::processFrame(const cv::Mat& frame, ProcessedFrame& processedFrame) {
    if (!validateFrame(frame)) {
        std::cerr << "Invalid frame for processing" << std::endl;
        return false;
    }
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    // Store original frame
    processedFrame.originalFrame = frame.clone();
    processedFrame.frameNumber = frameCounter_++;
    
    // Convert to grayscale
    if (frame.channels() == 3) {
        cv::cvtColor(frame, processedFrame.grayFrame, cv::COLOR_BGR2GRAY);
    } else {
        processedFrame.grayFrame = frame.clone();
    }
    
    // Compute gradients
    if (!computeGradients(processedFrame.grayFrame,
                         processedFrame.gradientX,
                         processedFrame.gradientY,
                         processedFrame.gradientMagnitude,
                         processedFrame.gradientDirection)) {
        std::cerr << "Failed to compute gradients" << std::endl;
        return false;
    }
    
    // Detect edges
    if (!detectEdges(processedFrame.grayFrame, processedFrame.edges)) {
        std::cerr << "Failed to detect edges" << std::endl;
        return false;
    }
    
    // Detect corners
    FeatureParams featureParams;
    if (!detectCorners(processedFrame.grayFrame, processedFrame.corners, featureParams)) {
        std::cerr << "Failed to detect corners" << std::endl;
    }
    
    // Compute optical flow if previous frame exists
    if (!previousFrame_.empty() && !processedFrame.corners.empty()) {
        OpticalFlowParams flowParams;
        computeSparseOpticalFlow(previousFrame_,
                                processedFrame.grayFrame,
                                processedFrame.corners,
                                processedFrame.motionVectors,
                                flowParams);
        
        // Visualize optical flow
        cv::Mat flowVis = processedFrame.originalFrame.clone();
        drawMotionVectors(flowVis, processedFrame.motionVectors);
        processedFrame.opticalFlowVis = flowVis;
    }
    
    // Extract HOG features
    HOGParams hogParams;
    extractHOGFeatures(processedFrame.grayFrame, processedFrame.hogDescriptor, hogParams);
    
    // Store current frame as previous for next iteration
    setPreviousFrame(processedFrame.grayFrame);
    
    // Calculate processing time
    auto endTime = std::chrono::high_resolution_clock::now();
    processedFrame.processingTime = std::chrono::duration_cast<std::chrono::microseconds>(
        endTime - startTime
    );
    
    return true;
}

// Compute image gradients using Sobel operator
bool FrameProcessor::computeGradients(const cv::Mat& frame,
                                     cv::Mat& gradX,
                                     cv::Mat& gradY,
                                     cv::Mat& gradMag,
                                     cv::Mat& gradDir,
                                     int ksize) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    // Ensure frame is grayscale
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Compute Sobel gradients
    // Gx = [-1 0 1; -2 0 2; -1 0 1] ⊗ I
    // Gy = [-1 -2 -1; 0 0 0; 1 2 1] ⊗ I
    cv::Sobel(gray, gradX, CV_32F, 1, 0, ksize);
    cv::Sobel(gray, gradY, CV_32F, 0, 1, ksize);
    
    // Compute gradient magnitude: ||∇I|| = √(Ix² + Iy²)
    cv::Mat gradX2, gradY2;
    cv::multiply(gradX, gradX, gradX2);
    cv::multiply(gradY, gradY, gradY2);
    cv::sqrt(gradX2 + gradY2, gradMag);
    
    // Compute gradient direction: θ = atan2(Iy, Ix)
    cv::phase(gradX, gradY, gradDir, true); // Angle in degrees
    
    return true;
}

// Detect edges using Canny edge detector
bool FrameProcessor::detectEdges(const cv::Mat& frame,
                                cv::Mat& edges,
                                double lowThreshold,
                                double highThreshold,
                                int apertureSize) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Apply Gaussian blur to reduce noise
    // G(x,y) = (1/2πσ²) exp(-(x²+y²)/2σ²)
    cv::Mat blurred;
    cv::GaussianBlur(gray, blurred, cv::Size(5, 5), 1.4);
    
    // Canny edge detection
    // Steps:
    // 1. Gradient computation (Sobel)
    // 2. Non-maximum suppression
    // 3. Double threshold
    // 4. Edge tracking by hysteresis
    cv::Canny(blurred, edges, lowThreshold, highThreshold, apertureSize);
    
    return true;
}

// Detect corner features
bool FrameProcessor::detectCorners(const cv::Mat& frame,
                                  std::vector<cv::Point2f>& corners,
                                  const FeatureParams& params) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // goodFeaturesToTrack uses Shi-Tomasi corner detector by default
    // or Harris corner detector if useHarrisDetector is true
    //
    // Shi-Tomasi: R = min(λ₁, λ₂)
    // Harris: R = det(M) - k·trace(M)²
    //
    // Structure tensor M:
    // M = Σ w(x,y) [Ix²    IxIy ]
    //               [IxIy   Iy²  ]
    
    cv::goodFeaturesToTrack(
        gray,
        corners,
        params.maxCorners,
        params.qualityLevel,
        params.minDistance,
        cv::Mat(),
        params.blockSize,
        params.useHarrisDetector,
        params.harrisK
    );
    
    // Refine corner locations to sub-pixel accuracy
    if (!corners.empty()) {
        cv::TermCriteria criteria(
            cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER,
            30,
            0.001
        );
        cv::cornerSubPix(gray, corners, cv::Size(10, 10), cv::Size(-1, -1), criteria);
    }
    
    return true;
}

// Compute sparse optical flow (Lucas-Kanade)
bool FrameProcessor::computeSparseOpticalFlow(const cv::Mat& prevFrame,
                                             const cv::Mat& currFrame,
                                             const std::vector<cv::Point2f>& prevPoints,
                                             std::vector<MotionVector>& motionVectors,
                                             const OpticalFlowParams& params) {
    if (!validateFrame(prevFrame) || !validateFrame(currFrame)) {
        return false;
    }
    
    if (prevPoints.empty()) {
        return false;
    }
    
    // Ensure frames are grayscale
    cv::Mat prevGray = prevFrame;
    cv::Mat currGray = currFrame;
    
    if (prevFrame.channels() == 3) {
        cv::cvtColor(prevFrame, prevGray, cv::COLOR_BGR2GRAY);
    }
    if (currFrame.channels() == 3) {
        cv::cvtColor(currFrame, currGray, cv::COLOR_BGR2GRAY);
    }
    
    // Lucas-Kanade optical flow
    // Solves: Ix·u + Iy·v = -It for each pixel in window
    // Least squares: [u, v]ᵀ = -(AᵀA)⁻¹Aᵀb
    // where A = [Ix Iy] and b = It
    
    std::vector<cv::Point2f> nextPoints;
    std::vector<uchar> status;
    std::vector<float> err;
    
    cv::TermCriteria criteria(
        cv::TermCriteria::COUNT | cv::TermCriteria::EPS,
        params.maxIterations,
        params.epsilon
    );
    
    cv::calcOpticalFlowPyrLK(
        prevGray,
        currGray,
        prevPoints,
        nextPoints,
        status,
        err,
        cv::Size(params.windowSize, params.windowSize),
        params.maxLevel,
        criteria,
        params.flags,
        params.minEigThreshold
    );
    
    // Create motion vectors
    motionVectors.clear();
    motionVectors.reserve(prevPoints.size());
    
    for (size_t i = 0; i < prevPoints.size(); i++) {
        if (status[i]) {
            MotionVector mv;
            mv.point = prevPoints[i];
            
            // Flow vector: (dx, dy)
            mv.flow.x = nextPoints[i].x - prevPoints[i].x;
            mv.flow.y = nextPoints[i].y - prevPoints[i].y;
            
            // Magnitude: ||v|| = √(dx² + dy²)
            mv.magnitude = std::sqrt(mv.flow.x * mv.flow.x + mv.flow.y * mv.flow.y);
            
            // Angle: θ = atan2(dy, dx)
            mv.angle = std::atan2(mv.flow.y, mv.flow.x);
            
            // Confidence based on tracking error (inverse relationship)
            mv.confidence = std::max(0.0f, 1.0f - err[i] / 50.0f);
            
            motionVectors.push_back(mv);
        }
    }
    
    return true;
}

// Compute dense optical flow (Farneback)
bool FrameProcessor::computeDenseOpticalFlow(const cv::Mat& prevFrame,
                                            const cv::Mat& currFrame,
                                            cv::Mat& flow,
                                            double pyrScale,
                                            int levels,
                                            int winsize,
                                            int iterations,
                                            int polyN,
                                            double polySigma) {
    if (!validateFrame(prevFrame) || !validateFrame(currFrame)) {
        return false;
    }
    
    cv::Mat prevGray = prevFrame;
    cv::Mat currGray = currFrame;
    
    if (prevFrame.channels() == 3) {
        cv::cvtColor(prevFrame, prevGray, cv::COLOR_BGR2GRAY);
    }
    if (currFrame.channels() == 3) {
        cv::cvtColor(currFrame, currGray, cv::COLOR_BGR2GRAY);
    }
    
    // Farneback optical flow
    // Approximates neighborhoods with polynomial expansion:
    // f(x) ≈ xᵀA₁x + b₁ᵀx + c₁
    // Estimates displacement d from polynomial coefficients
    cv::calcOpticalFlowFarneback(
        prevGray,
        currGray,
        flow,
        pyrScale,
        levels,
        winsize,
        iterations,
        polyN,
        polySigma,
        0
    );
    
    return true;
}

// Extract HOG features
bool FrameProcessor::extractHOGFeatures(const cv::Mat& frame,
                                       std::vector<float>& descriptor,
                                       const HOGParams& params) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Resize to HOG window size
    cv::Mat resized;
    cv::resize(gray, resized, params.winSize);
    
    // Configure HOG descriptor
    cv::HOGDescriptor hog(
        params.winSize,
        params.blockSize,
        params.blockStride,
        params.cellSize,
        params.nbins
    );
    
    // Compute HOG descriptor
    // Algorithm:
    // 1. Compute gradients
    // 2. Create cell histograms (quantized orientations)
    // 3. Normalize blocks: v' = v / √(||v||² + ε²)
    std::vector<cv::Point> locations;
    hog.compute(resized, descriptor, cv::Size(0, 0), cv::Size(0, 0), locations);
    
    return true;
}

// Extract SIFT features
bool FrameProcessor::extractSIFTFeatures(const cv::Mat& frame,
                                        std::vector<cv::KeyPoint>& keypoints,
                                        cv::Mat& descriptors,
                                        int nFeatures) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Create SIFT detector
    cv::Ptr<cv::SIFT> sift;
    if (nFeatures > 0) {
        sift = cv::SIFT::create(nFeatures);
    } else {
        sift = cv::SIFT::create();
    }
    
    // Detect and compute SIFT features
    // SIFT algorithm:
    // 1. Scale-space extrema detection (DoG pyramid)
    // 2. Keypoint localization
    // 3. Orientation assignment
    // 4. Descriptor generation (128-dimensional)
    sift->detectAndCompute(gray, cv::Mat(), keypoints, descriptors);
    
    return true;
}

// Extract ORB features
bool FrameProcessor::extractORBFeatures(const cv::Mat& frame,
                                       std::vector<cv::KeyPoint>& keypoints,
                                       cv::Mat& descriptors,
                                       int nFeatures) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Create ORB detector
    cv::Ptr<cv::ORB> orb = cv::ORB::create(nFeatures);
    
    // Detect and compute ORB features
    // ORB: Oriented FAST and Rotated BRIEF
    // - FAST corner detection
    // - Orientation via intensity centroid
    // - BRIEF binary descriptor with rotation
    orb->detectAndCompute(gray, cv::Mat(), keypoints, descriptors);
    
    return true;
}

// Apply morphological operations
bool FrameProcessor::applyMorphology(const cv::Mat& src,
                                    cv::Mat& dst,
                                    int operation,
                                    int kernelSize,
                                    int kernelShape,
                                    int iterations) {
    if (!validateFrame(src)) {
        return false;
    }
    
    // Create structuring element
    cv::Mat kernel = cv::getStructuringElement(
        kernelShape,
        cv::Size(kernelSize, kernelSize)
    );
    
    // Apply morphological operation
    // Erosion: A ⊖ B = {z | Bz ⊆ A}
    // Dilation: A ⊕ B = {z | B̂z ∩ A ≠ ∅}
    // Opening: (A ⊖ B) ⊕ B (removes small objects)
    // Closing: (A ⊕ B) ⊖ B (fills small holes)
    cv::morphologyEx(src, dst, operation, kernel, cv::Point(-1, -1), iterations);
    
    return true;
}

// Compute histogram
bool FrameProcessor::computeHistogram(const cv::Mat& frame, cv::Mat& histogram) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Histogram parameters
    int histSize = 256;
    float range[] = {0, 256};
    const float* histRange = {range};
    
    // Calculate histogram: H(i) = #{pixels with intensity i}
    cv::calcHist(&gray, 1, 0, cv::Mat(), histogram, 1, &histSize, &histRange);
    
    return true;
}

// Normalize histogram
void FrameProcessor::normalizeHistogram(cv::Mat& histogram) {
    // Normalize to probability distribution
    // H'(i) = H(i) / Σⱼ H(j)
    double sum = cv::sum(histogram)[0];
    if (sum > 0) {
        histogram /= sum;
    }
}

// Apply bilateral filter
bool FrameProcessor::applyBilateralFilter(const cv::Mat& src,
                                         cv::Mat& dst,
                                         int d,
                                         double sigmaColor,
                                         double sigmaSpace) {
    if (!validateFrame(src)) {
        return false;
    }
    
    // Bilateral filter: edge-preserving smoothing
    // BF[I]p = (1/Wp) Σq Gσs(||p-q||) · Gσr(|Ip-Iq|) · Iq
    // - Spatial Gaussian: Gσs weights based on distance
    // - Range Gaussian: Gσr weights based on intensity difference
    cv::bilateralFilter(src, dst, d, sigmaColor, sigmaSpace);
    
    return true;
}

// Non-maximum suppression
bool FrameProcessor::nonMaximumSuppression(const cv::Mat& gradMag,
                                          const cv::Mat& gradDir,
                                          cv::Mat& suppressed) {
    if (!validateFrame(gradMag) || !validateFrame(gradDir)) {
        return false;
    }
    
    suppressed = cv::Mat::zeros(gradMag.size(), gradMag.type());
    
    for (int y = 1; y < gradMag.rows - 1; y++) {
        for (int x = 1; x < gradMag.cols - 1; x++) {
            float angle = gradDir.at<float>(y, x);
            float mag = gradMag.at<float>(y, x);
            
            // Quantize angle to 0, 45, 90, 135 degrees
            angle = std::fmod(angle + 180.0f, 180.0f);
            
            float mag1, mag2;
            
            // Check neighbors in gradient direction
            if ((angle >= 0 && angle < 22.5) || (angle >= 157.5 && angle < 180)) {
                // 0 degrees: horizontal
                mag1 = gradMag.at<float>(y, x - 1);
                mag2 = gradMag.at<float>(y, x + 1);
            } else if (angle >= 22.5 && angle < 67.5) {
                // 45 degrees: diagonal /
                mag1 = gradMag.at<float>(y - 1, x + 1);
                mag2 = gradMag.at<float>(y + 1, x - 1);
            } else if (angle >= 67.5 && angle < 112.5) {
                // 90 degrees: vertical
                mag1 = gradMag.at<float>(y - 1, x);
                mag2 = gradMag.at<float>(y + 1, x);
            } else {
                // 135 degrees: diagonal \
                mag1 = gradMag.at<float>(y - 1, x - 1);
                mag2 = gradMag.at<float>(y + 1, x + 1);
            }
            
            // Suppress if not local maximum
            if (mag >= mag1 && mag >= mag2) {
                suppressed.at<float>(y, x) = mag;
            }
        }
    }
    
    return true;
}

// Visualize optical flow
bool FrameProcessor::visualizeOpticalFlow(const cv::Mat& flow, cv::Mat& visualization) {
    if (flow.empty() || flow.channels() != 2) {
        return false;
    }
    
    cv::Mat magnitude, angle;
    flowToPolar(flow, magnitude, angle);
    
    // Normalize magnitude
    double maxMag;
    cv::minMaxLoc(magnitude, nullptr, &maxMag);
    magnitude *= 255.0 / maxMag;
    
    // Create HSV image
    // Hue: flow direction (0-360°)
    // Saturation: 255 (full)
    // Value: flow magnitude
    cv::Mat hsv(flow.size(), CV_8UC3);
    
    for (int y = 0; y < flow.rows; y++) {
        for (int x = 0; x < flow.cols; x++) {
            float ang = angle.at<float>(y, x);
            float mag = magnitude.at<float>(y, x);
            
            hsv.at<cv::Vec3b>(y, x)[0] = static_cast<uchar>(ang * 180.0f / CV_PI / 2.0f);
            hsv.at<cv::Vec3b>(y, x)[1] = 255;
            hsv.at<cv::Vec3b>(y, x)[2] = static_cast<uchar>(std::min(mag, 255.0f));
        }
    }
    
    // Convert HSV to BGR
    cv::cvtColor(hsv, visualization, cv::COLOR_HSV2BGR);
    
    return true;
}

// Draw motion vectors
void FrameProcessor::drawMotionVectors(cv::Mat& image,
                                      const std::vector<MotionVector>& motionVectors,
                                      const cv::Scalar& color,
                                      float scale) {
    for (const auto& mv : motionVectors) {
        if (mv.magnitude < 0.5f) continue; // Skip very small movements
        
        cv::Point2f start = mv.point;
        cv::Point2f end = start + mv.flow * scale;
        
        // Draw arrow
        cv::arrowedLine(image, start, end, color, 1, cv::LINE_AA, 0, 0.3);
        
        // Draw point
        cv::circle(image, start, 2, cv::Scalar(0, 255, 255), -1);
    }
}

// Build Gaussian pyramid
bool FrameProcessor::buildGaussianPyramid(const cv::Mat& frame,
                                         std::vector<cv::Mat>& pyramid,
                                         int levels) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    pyramid.clear();
    pyramid.push_back(frame.clone());
    
    // Build pyramid: I_k = G * ↓(I_{k-1})
    for (int i = 1; i < levels; i++) {
        cv::Mat down;
        cv::pyrDown(pyramid[i - 1], down);
        pyramid.push_back(down);
    }
    
    return true;
}

// Build Laplacian pyramid
bool FrameProcessor::buildLaplacianPyramid(const cv::Mat& frame,
                                          std::vector<cv::Mat>& pyramid,
                                          int levels) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    // First build Gaussian pyramid
    std::vector<cv::Mat> gaussPyramid;
    buildGaussianPyramid(frame, gaussPyramid, levels);
    
    pyramid.clear();
    
    // Compute Laplacian: L_k = G_k - upsample(G_{k+1})
    for (int i = 0; i < levels - 1; i++) {
        cv::Mat up;
        cv::pyrUp(gaussPyramid[i + 1], up, gaussPyramid[i].size());
        
        cv::Mat laplacian;
        cv::subtract(gaussPyramid[i], up, laplacian);
        pyramid.push_back(laplacian);
    }
    
    // Add smallest Gaussian level
    pyramid.push_back(gaussPyramid[levels - 1]);
    
    return true;
}

// Compute structure tensor
bool FrameProcessor::computeStructureTensor(const cv::Mat& frame,
                                           cv::Mat& M11,
                                           cv::Mat& M12,
                                           cv::Mat& M22,
                                           int windowSize) {
    if (!validateFrame(frame)) {
        return false;
    }
    
    cv::Mat gray = frame;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    }
    
    // Compute gradients
    cv::Mat Ix, Iy;
    cv::Sobel(gray, Ix, CV_32F, 1, 0, 3);
    cv::Sobel(gray, Iy, CV_32F, 0, 1, 3);
    
    // Compute products
    cv::Mat Ix2, Iy2, IxIy;
    cv::multiply(Ix, Ix, Ix2);
    cv::multiply(Iy, Iy, Iy2);
    cv::multiply(Ix, Iy, IxIy);
    
    // Apply Gaussian smoothing (summation window)
    // M = G_σ * [Ix²   IxIy]
    //           [IxIy  Iy² ]
    cv::GaussianBlur(Ix2, M11, cv::Size(windowSize, windowSize), 2.0);
    cv::GaussianBlur(IxIy, M12, cv::Size(windowSize, windowSize), 2.0);
    cv::GaussianBlur(Iy2, M22, cv::Size(windowSize, windowSize), 2.0);
    
    return true;
}

// Convert flow to polar coordinates
void FrameProcessor::flowToPolar(const cv::Mat& flow, cv::Mat& magnitude, cv::Mat& angle) {
    std::vector<cv::Mat> flowChannels(2);
    cv::split(flow, flowChannels);
    
    // Compute polar coordinates
    // magnitude = √(u² + v²)
    // angle = atan2(v, u)
    cv::cartToPolar(flowChannels[0], flowChannels[1], magnitude, angle);
}

// Set previous frame
void FrameProcessor::setPreviousFrame(const cv::Mat& frame) {
    if (frame.channels() == 3) {
        cv::cvtColor(frame, previousFrame_, cv::COLOR_BGR2GRAY);
    } else {
        previousFrame_ = frame.clone();
    }
}

// Get previous frame
cv::Mat FrameProcessor::getPreviousFrame() const {
    return previousFrame_.clone();
}

// Validate frame
bool FrameProcessor::validateFrame(const cv::Mat& frame) const {
    return !frame.empty() && 
           frame.cols > 0 && 
           frame.rows > 0;
}

// Reset processor
void FrameProcessor::reset() {
    previousFrame_.release();
    frameCounter_ = 0;
}

} // namespace Core
} // namespace MotionTracking
