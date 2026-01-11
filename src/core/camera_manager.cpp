#include "core/camera_manager.h"
#include <iostream>
#include <cmath>
#include <algorithm>
#include <numeric>

namespace MotionTracking {
namespace Core {

// Constructor
CameraManager::CameraManager(const CameraConfig& config)
    : config_(config)
    , bufferHead_(0)
    , bufferTail_(0)
    , isCalibrated_(false)
    , isRunning_(false)
    , shouldStop_(false)
    , currentFPS_(0.0)
    , frameCount_(0)
{
    // Initialize frame buffer
    frameBuffer_.resize(config_.bufferSize);
    
    // Initialize camera matrix as identity
    cameraMatrix_ = cv::Mat::eye(3, 3, CV_64F);
    distortionCoeffs_ = cv::Mat::zeros(5, 1, CV_64F);
}

// Destructor
CameraManager::~CameraManager() {
    release();
}

// Initialize camera
bool CameraManager::initialize() {
    try {
        // Create VideoCapture object
        camera_ = std::make_unique<cv::VideoCapture>(config_.deviceId, config_.apiPreference);
        
        if (!camera_->isOpened()) {
            std::cerr << "Error: Cannot open camera device " << config_.deviceId << std::endl;
            return false;
        }
        
        // Set camera properties
        if (!setCameraProperties()) {
            std::cerr << "Warning: Some camera properties could not be set" << std::endl;
        }
        
        // Test capture
        cv::Mat testFrame;
        if (!camera_->read(testFrame) || testFrame.empty()) {
            std::cerr << "Error: Cannot read from camera" << std::endl;
            return false;
        }
        
        std::cout << "Camera initialized successfully" << std::endl;
        std::cout << "Resolution: " << testFrame.cols << "x" << testFrame.rows << std::endl;
        std::cout << "Channels: " << testFrame.channels() << std::endl;
        
        return true;
        
    } catch (const cv::Exception& e) {
        std::cerr << "OpenCV Exception: " << e.what() << std::endl;
        return false;
    }
}

// Set camera properties
bool CameraManager::setCameraProperties() {
    if (!camera_ || !camera_->isOpened()) {
        return false;
    }
    
    bool success = true;
    
    // Set resolution
    success &= camera_->set(cv::CAP_PROP_FRAME_WIDTH, config_.width);
    success &= camera_->set(cv::CAP_PROP_FRAME_HEIGHT, config_.height);
    
    // Set FPS
    success &= camera_->set(cv::CAP_PROP_FPS, config_.fps);
    
    // Set exposure
    if (config_.autoExposure) {
        camera_->set(cv::CAP_PROP_AUTO_EXPOSURE, 1.0);
    } else {
        camera_->set(cv::CAP_PROP_AUTO_EXPOSURE, 0.0);
        camera_->set(cv::CAP_PROP_EXPOSURE, config_.exposureValue);
    }
    
    // Set brightness, contrast, saturation
    camera_->set(cv::CAP_PROP_BRIGHTNESS, config_.brightness);
    camera_->set(cv::CAP_PROP_CONTRAST, config_.contrast);
    camera_->set(cv::CAP_PROP_SATURATION, config_.saturation);
    
    // Set buffer size
    camera_->set(cv::CAP_PROP_BUFFERSIZE, 1);
    
    return success;
}

// Start continuous capture
bool CameraManager::startCapture() {
    if (!camera_ || !camera_->isOpened()) {
        std::cerr << "Error: Camera not initialized" << std::endl;
        return false;
    }
    
    if (isRunning_.load()) {
        std::cerr << "Warning: Capture already running" << std::endl;
        return true;
    }
    
    shouldStop_.store(false);
    isRunning_.store(true);
    
    // Start capture thread
    captureThread_ = std::make_unique<std::thread>(&CameraManager::captureThreadFunction, this);
    
    std::cout << "Background capture started" << std::endl;
    return true;
}

// Stop capture
void CameraManager::stopCapture() {
    if (!isRunning_.load()) {
        return;
    }
    
    shouldStop_.store(true);
    
    if (captureThread_ && captureThread_->joinable()) {
        captureThread_->join();
    }
    
    isRunning_.store(false);
    std::cout << "Background capture stopped" << std::endl;
}

// Capture thread function
void CameraManager::captureThreadFunction() {
    lastFrameTime_ = std::chrono::high_resolution_clock::now();
    
    while (!shouldStop_.load()) {
        cv::Mat frame;
        
        auto startTime = std::chrono::high_resolution_clock::now();
        
        if (camera_->read(frame) && !frame.empty()) {
            // Add frame to buffer
            addFrameToBuffer(frame);
            
            // Update FPS
            updateFPS();
            
            // Increment frame counter
            frameCount_.fetch_add(1);
            
        } else {
            std::cerr << "Warning: Failed to capture frame" << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        
        // Small sleep to prevent busy-waiting
        std::this_thread::sleep_for(std::chrono::microseconds(100));
    }
}

// Add frame to circular buffer
void CameraManager::addFrameToBuffer(const cv::Mat& frame) {
    std::lock_guard<std::mutex> lock(bufferMutex_);
    
    // Clone frame to buffer
    frame.copyTo(frameBuffer_[bufferHead_]);
    
    // Update head pointer (circular buffer)
    bufferHead_ = (bufferHead_ + 1) % config_.bufferSize;
    
    // If buffer is full, move tail
    if (bufferHead_ == bufferTail_) {
        bufferTail_ = (bufferTail_ + 1) % config_.bufferSize;
    }
}

// Get latest frame from buffer
bool CameraManager::getLatestFrameFromBuffer(cv::Mat& frame) {
    std::lock_guard<std::mutex> lock(bufferMutex_);
    
    // Check if buffer is empty
    if (bufferHead_ == bufferTail_) {
        return false;
    }
    
    // Get most recent frame (head - 1)
    size_t latestIndex = (bufferHead_ == 0) ? (config_.bufferSize - 1) : (bufferHead_ - 1);
    
    if (frameBuffer_[latestIndex].empty()) {
        return false;
    }
    
    frameBuffer_[latestIndex].copyTo(frame);
    return true;
}

// Get frame (from buffer or direct capture)
bool CameraManager::getFrame(cv::Mat& frame, int waitMs) {
    if (isRunning_.load()) {
        // Get from buffer
        auto startTime = std::chrono::high_resolution_clock::now();
        
        while (waitMs > 0) {
            if (getLatestFrameFromBuffer(frame)) {
                return true;
            }
            
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            
            auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::high_resolution_clock::now() - startTime
            ).count();
            
            if (elapsed >= waitMs) {
                break;
            }
        }
        
        return getLatestFrameFromBuffer(frame);
        
    } else {
        // Direct capture
        return captureFrame(frame);
    }
}

// Capture single frame
bool CameraManager::captureFrame(cv::Mat& frame) {
    if (!camera_ || !camera_->isOpened()) {
        return false;
    }
    
    if (!camera_->read(frame) || frame.empty()) {
        return false;
    }
    
    frameCount_.fetch_add(1);
    return true;
}

// Get preprocessed frame
bool CameraManager::getPreprocessedFrame(cv::Mat& frame, bool normalize, const cv::Size& resize) {
    cv::Mat rawFrame;
    
    if (!getFrame(rawFrame)) {
        return false;
    }
    
    try {
        // 1. Convert to RGB (OpenCV uses BGR by default)
        cv::Mat rgbFrame;
        cv::cvtColor(rawFrame, rgbFrame, cv::COLOR_BGR2RGB);
        
        // 2. Apply Gaussian blur for noise reduction
        // Gaussian kernel: G(x,y) = (1/2πσ²) exp(-(x²+y²)/2σ²)
        cv::Mat blurred;
        double sigma = 1.5;
        int kernelSize = 2 * static_cast<int>(3 * sigma) + 1; // 3σ rule
        cv::GaussianBlur(rgbFrame, blurred, cv::Size(kernelSize, kernelSize), sigma);
        
        // 3. Resize if needed
        cv::Mat resized;
        if (resize.width > 0 && resize.height > 0) {
            cv::resize(blurred, resized, resize, 0, 0, cv::INTER_LINEAR);
        } else {
            resized = blurred;
        }
        
        // 4. Normalize to [0, 1] range
        if (normalize) {
            resized.convertTo(frame, CV_32FC3, 1.0 / 255.0);
        } else {
            frame = resized;
        }
        
        return true;
        
    } catch (const cv::Exception& e) {
        std::cerr << "Preprocessing error: " << e.what() << std::endl;
        return false;
    }
}

// Compute frame statistics
FrameStatistics CameraManager::computeFrameStatistics(const cv::Mat& frame) {
    FrameStatistics stats;
    
    if (frame.empty()) {
        return stats;
    }
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    // Convert to grayscale for analysis
    cv::Mat gray;
    if (frame.channels() == 3) {
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = frame.clone();
    }
    
    // Convert to float for accurate calculations
    cv::Mat floatGray;
    gray.convertTo(floatGray, CV_32F);
    
    // Compute mean: μ = (1/N) Σᵢ xᵢ
    cv::Scalar meanScalar = cv::mean(floatGray);
    stats.meanIntensity = meanScalar[0];
    
    // Compute variance: σ² = (1/N) Σᵢ (xᵢ - μ)²
    cv::Mat diff = floatGray - stats.meanIntensity;
    cv::Mat squared;
    cv::multiply(diff, diff, squared);
    cv::Scalar varianceScalar = cv::mean(squared);
    stats.variance = varianceScalar[0];
    
    // Standard deviation: σ = √(σ²)
    stats.standardDeviation = std::sqrt(stats.variance);
    
    // Signal-to-noise ratio: SNR = 20 log₁₀(μ/σ)
    if (stats.standardDeviation > 1e-6) {
        stats.signalToNoiseRatio = 20.0 * std::log10(stats.meanIntensity / stats.standardDeviation);
    } else {
        stats.signalToNoiseRatio = 0.0;
    }
    
    // Compute sharpness using Laplacian variance
    stats.sharpness = computeLaplacianVariance(gray);
    
    // Total pixels
    stats.totalPixels = gray.total();
    
    // Capture time
    auto endTime = std::chrono::high_resolution_clock::now();
    stats.captureTime = std::chrono::duration_cast<std::chrono::microseconds>(endTime - startTime);
    
    return stats;
}

// Compute Laplacian variance (sharpness metric)
double CameraManager::computeLaplacianVariance(const cv::Mat& frame) {
    // Apply Laplacian operator
    // Kernel: [ 0  1  0]
    //         [ 1 -4  1]
    //         [ 0  1  0]
    cv::Mat laplacian;
    cv::Laplacian(frame, laplacian, CV_64F);
    
    // Compute variance of Laplacian
    cv::Scalar mean, stddev;
    cv::meanStdDev(laplacian, mean, stddev);
    
    // Variance = σ²
    return stddev[0] * stddev[0];
}

// Camera calibration
bool CameraManager::calibrateCamera(int numSamples) {
    std::cout << "Starting camera calibration with " << numSamples << " samples..." << std::endl;
    
    // Checkerboard parameters
    cv::Size boardSize(9, 6); // Internal corners
    float squareSize = 25.0f; // mm
    
    // Prepare object points (3D points in real world space)
    std::vector<cv::Point3f> objectPoints;
    for (int i = 0; i < boardSize.height; i++) {
        for (int j = 0; j < boardSize.width; j++) {
            objectPoints.push_back(cv::Point3f(j * squareSize, i * squareSize, 0.0f));
        }
    }
    
    std::vector<std::vector<cv::Point3f>> objectPointsArray;
    std::vector<std::vector<cv::Point2f>> imagePointsArray;
    
    cv::Size imageSize;
    int samplesCollected = 0;
    
    std::cout << "Press SPACE to capture calibration image, ESC to finish early" << std::endl;
    
    while (samplesCollected < numSamples) {
        cv::Mat frame;
        if (!captureFrame(frame)) {
            std::cerr << "Failed to capture frame" << std::endl;
            continue;
        }
        
        imageSize = frame.size();
        
        // Convert to grayscale
        cv::Mat gray;
        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);
        
        // Find checkerboard corners
        std::vector<cv::Point2f> corners;
        bool found = cv::findChessboardCorners(gray, boardSize, corners,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE);
        
        if (found) {
            // Refine corner positions
            // Sub-pixel accuracy: iteratively minimize ||I(p) - I(p₀)||²
            cv::TermCriteria criteria(cv::TermCriteria::EPS | cv::TermCriteria::MAX_ITER, 30, 0.001);
            cv::cornerSubPix(gray, corners, cv::Size(11, 11), cv::Size(-1, -1), criteria);
            
            // Draw corners
            cv::drawChessboardCorners(frame, boardSize, corners, found);
            
            // Wait for user input
            cv::imshow("Calibration", frame);
            int key = cv::waitKey(1);
            
            if (key == 32) { // SPACE
                objectPointsArray.push_back(objectPoints);
                imagePointsArray.push_back(corners);
                samplesCollected++;
                std::cout << "Sample " << samplesCollected << "/" << numSamples << " captured" << std::endl;
            } else if (key == 27) { // ESC
                break;
            }
        } else {
            cv::imshow("Calibration", frame);
            cv::waitKey(1);
        }
    }
    
    cv::destroyWindow("Calibration");
    
    if (samplesCollected < 3) {
        std::cerr << "Not enough samples for calibration (minimum 3 required)" << std::endl;
        return false;
    }
    
    // Perform calibration using Zhang's method
    // Minimize reprojection error: Σᵢ ||mᵢ - m̂(K, D, R, t, Mᵢ)||²
    std::vector<cv::Mat> rvecs, tvecs;
    double rms = cv::calibrateCamera(
        objectPointsArray,
        imagePointsArray,
        imageSize,
        cameraMatrix_,
        distortionCoeffs_,
        rvecs,
        tvecs,
        cv::CALIB_FIX_K3 // Fix k3 coefficient
    );
    
    std::cout << "Calibration complete!" << std::endl;
    std::cout << "RMS reprojection error: " << rms << " pixels" << std::endl;
    std::cout << "Camera matrix K:" << std::endl << cameraMatrix_ << std::endl;
    std::cout << "Distortion coefficients [k1, k2, p1, p2, k3]:" << std::endl 
              << distortionCoeffs_.t() << std::endl;
    
    isCalibrated_ = true;
    return rms < 1.0; // Good calibration if RMS < 1 pixel
}

// Undistort frame
bool CameraManager::undistortFrame(const cv::Mat& src, cv::Mat& dst) {
    if (!isCalibrated_) {
        std::cerr << "Camera not calibrated" << std::endl;
        return false;
    }
    
    if (src.empty()) {
        return false;
    }
    
    // Apply undistortion
    // Corrects radial distortion: r' = r(1 + k₁r² + k₂r⁴ + k₃r⁶)
    // and tangential distortion: Δx = 2p₁xy + p₂(r² + 2x²)
    cv::undistort(src, dst, cameraMatrix_, distortionCoeffs_);
    
    return true;
}

// Enhance contrast using CLAHE
void CameraManager::enhanceContrast(const cv::Mat& src, cv::Mat& dst) {
    cv::Mat lab;
    cv::cvtColor(src, lab, cv::COLOR_BGR2Lab);
    
    // Split channels
    std::vector<cv::Mat> labChannels;
    cv::split(lab, labChannels);
    
    // Apply CLAHE to L channel
    // CLAHE: Contrast Limited Adaptive Histogram Equalization
    // Clips histogram at threshold to prevent noise amplification
    cv::Ptr<cv::CLAHE> clahe = cv::createCLAHE(2.0, cv::Size(8, 8));
    clahe->apply(labChannels[0], labChannels[0]);
    
    // Merge channels
    cv::merge(labChannels, lab);
    cv::cvtColor(lab, dst, cv::COLOR_Lab2BGR);
}

// Adjust parameter
bool CameraManager::adjustParameter(const std::string& param, double value) {
    if (!camera_ || !camera_->isOpened()) {
        return false;
    }
    
    if (param == "brightness") {
        return camera_->set(cv::CAP_PROP_BRIGHTNESS, value);
    } else if (param == "contrast") {
        return camera_->set(cv::CAP_PROP_CONTRAST, value);
    } else if (param == "saturation") {
        return camera_->set(cv::CAP_PROP_SATURATION, value);
    } else if (param == "exposure") {
        camera_->set(cv::CAP_PROP_AUTO_EXPOSURE, 0.0);
        return camera_->set(cv::CAP_PROP_EXPOSURE, value);
    } else if (param == "gain") {
        return camera_->set(cv::CAP_PROP_GAIN, value);
    } else {
        std::cerr << "Unknown parameter: " << param << std::endl;
        return false;
    }
}

// Set auto white balance
bool CameraManager::setAutoWhiteBalance(bool enable) {
    if (!camera_ || !camera_->isOpened()) {
        return false;
    }
    
    return camera_->set(cv::CAP_PROP_AUTO_WB, enable ? 1.0 : 0.0);
}

// Update FPS calculation
void CameraManager::updateFPS() {
    auto currentTime = std::chrono::high_resolution_clock::now();
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        currentTime - lastFrameTime_
    ).count();
    
    if (elapsed > 0) {
        double instantFPS = 1000.0 / elapsed;
        
        // Exponential moving average: FPS_new = α * FPS_instant + (1-α) * FPS_prev
        std::lock_guard<std::mutex> lock(fpsMutex_);
        const double alpha = 0.1;
        currentFPS_ = alpha * instantFPS + (1.0 - alpha) * currentFPS_;
    }
    
    lastFrameTime_ = currentTime;
}

// Validate frame
bool CameraManager::validateFrame(const cv::Mat& frame) const {
    return !frame.empty() && 
           frame.cols > 0 && 
           frame.rows > 0 && 
           (frame.type() == CV_8UC1 || frame.type() == CV_8UC3 || frame.type() == CV_32FC3);
}

// Get camera matrix
cv::Mat CameraManager::getCameraMatrix() const {
    return cameraMatrix_.clone();
}

// Get distortion coefficients
cv::Mat CameraManager::getDistortionCoefficients() const {
    return distortionCoeffs_.clone();
}

// Get current FPS
double CameraManager::getCurrentFPS() const {
    std::lock_guard<std::mutex> lock(fpsMutex_);
    return currentFPS_;
}

// Get configuration
const CameraConfig& CameraManager::getConfig() const {
    return config_;
}

// Get buffer size
size_t CameraManager::getBufferSize() const {
    std::lock_guard<std::mutex> lock(bufferMutex_);
    if (bufferHead_ >= bufferTail_) {
        return bufferHead_ - bufferTail_;
    } else {
        return config_.bufferSize - bufferTail_ + bufferHead_;
    }
}

// Check if camera is open
bool CameraManager::isOpen() const {
    return camera_ && camera_->isOpened();
}

// Check if capturing
bool CameraManager::isCapturing() const {
    return isRunning_.load();
}

// Release camera
void CameraManager::release() {
    stopCapture();
    
    if (camera_) {
        camera_->release();
        camera_.reset();
    }
    
    frameCount_.store(0);
    std::cout << "Camera released" << std::endl;
}

// Reset camera
bool CameraManager::reset() {
    release();
    return initialize();
}

} // namespace Core
} // namespace MotionTracking
