#ifndef CAMERA_MANAGER_H
#define CAMERA_MANAGER_H

#include <opencv2/opencv.hpp>
#include <opencv2/videoio.hpp>
#include <opencv2/core.hpp>
#include <string>
#include <memory>
#include <vector>
#include <chrono>
#include <mutex>
#include <atomic>
#include <thread>

namespace MotionTracking {
namespace Core {

/**
 * @brief Camera configuration structure
 * 
 * Contains all parameters for camera initialization and frame processing
 */
struct CameraConfig {
    int deviceId;                    // Camera device ID (0 for default)
    int width;                       // Frame width in pixels
    int height;                      // Frame height in pixels
    double fps;                      // Frames per second
    int apiPreference;               // OpenCV capture API (CAP_ANY, CAP_V4L2, etc.)
    bool autoExposure;               // Enable auto exposure
    double exposureValue;            // Manual exposure value (-13 to -1)
    double brightness;               // Brightness level (0.0 to 1.0)
    double contrast;                 // Contrast level (0.0 to 1.0)
    double saturation;               // Saturation level (0.0 to 1.0)
    int bufferSize;                  // Frame buffer size
    bool useGPU;                     // Enable GPU acceleration
    
    // Default constructor with sensible defaults
    CameraConfig() 
        : deviceId(0)
        , width(640)
        , height(480)
        , fps(30.0)
        , apiPreference(cv::CAP_ANY)
        , autoExposure(true)
        , exposureValue(-6.0)
        , brightness(0.5)
        , contrast(0.5)
        , saturation(0.5)
        , bufferSize(3)
        , useGPU(false)
    {}
};

/**
 * @brief Frame statistics for performance monitoring
 * 
 * Mathematical metrics:
 * - Mean intensity: μ = (1/N) Σ I(x,y)
 * - Variance: σ² = (1/N) Σ (I(x,y) - μ)²
 * - SNR: 20 log₁₀(μ/σ)
 */
struct FrameStatistics {
    double meanIntensity;            // Average pixel intensity
    double variance;                 // Pixel intensity variance
    double standardDeviation;        // Standard deviation σ
    double signalToNoiseRatio;       // SNR in dB
    double sharpness;                // Laplacian variance (sharpness metric)
    size_t totalPixels;              // Total number of pixels
    std::chrono::microseconds captureTime; // Time to capture frame
    
    FrameStatistics() 
        : meanIntensity(0.0)
        , variance(0.0)
        , standardDeviation(0.0)
        , signalToNoiseRatio(0.0)
        , sharpness(0.0)
        , totalPixels(0)
        , captureTime(0)
    {}
};

/**
 * @brief Camera Manager Class
 * 
 * Manages camera initialization, frame capture, and preprocessing.
 * Implements thread-safe operations for real-time video processing.
 * 
 * Key Features:
 * - Multi-threaded frame capture
 * - Automatic calibration and white balance
 * - Frame buffering with circular buffer
 * - Statistical analysis of frames
 * - GPU acceleration support
 * 
 * Mathematical Operations:
 * - Image normalization: I_norm = (I - μ) / σ
 * - Histogram equalization: CLAHE algorithm
 * - Gaussian blur: G(x,y) = (1/2πσ²) exp(-(x²+y²)/2σ²)
 */
class CameraManager {
public:
    /**
     * @brief Constructor
     * @param config Camera configuration parameters
     */
    explicit CameraManager(const CameraConfig& config = CameraConfig());
    
    /**
     * @brief Destructor - releases camera resources
     */
    ~CameraManager();
    
    // Delete copy constructor and assignment operator
    CameraManager(const CameraManager&) = delete;
    CameraManager& operator=(const CameraManager&) = delete;
    
    /**
     * @brief Initialize camera with specified configuration
     * @return true if initialization successful, false otherwise
     */
    bool initialize();
    
    /**
     * @brief Start continuous frame capture in background thread
     * @return true if started successfully
     */
    bool startCapture();
    
    /**
     * @brief Stop background frame capture
     */
    void stopCapture();
    
    /**
     * @brief Get the latest captured frame
     * @param frame Output frame (CV_8UC3 BGR format)
     * @param waitMs Maximum wait time in milliseconds (0 = no wait)
     * @return true if frame retrieved successfully
     */
    bool getFrame(cv::Mat& frame, int waitMs = 0);
    
    /**
     * @brief Get preprocessed frame ready for neural network input
     * @param frame Output preprocessed frame
     * @param normalize Apply normalization (0-1 range)
     * @param resize Target size for resizing
     * @return true if successful
     * 
     * Preprocessing pipeline:
     * 1. Color space conversion (BGR → RGB/Grayscale)
     * 2. Gaussian blur: σ = 1.5
     * 3. Normalization: x' = (x - μ) / σ
     * 4. Resize using bilinear interpolation
     */
    bool getPreprocessedFrame(cv::Mat& frame, bool normalize = true, 
                              const cv::Size& resize = cv::Size(224, 224));
    
    /**
     * @brief Capture single frame (blocking call)
     * @param frame Output frame
     * @return true if capture successful
     */
    bool captureFrame(cv::Mat& frame);
    
    /**
     * @brief Get frame statistics for quality assessment
     * @param frame Input frame to analyze
     * @return FrameStatistics structure
     * 
     * Computes:
     * - Mean: μ = (1/N) Σᵢ xᵢ
     * - Variance: σ² = (1/N) Σᵢ (xᵢ - μ)²
     * - SNR: 20 log₁₀(μ_signal / σ_noise)
     * - Sharpness: Var(∇²I) using Laplacian operator
     */
    FrameStatistics computeFrameStatistics(const cv::Mat& frame);
    
    /**
     * @brief Perform automatic camera calibration
     * @param numSamples Number of calibration frames to capture
     * @return true if calibration successful
     * 
     * Uses checkerboard pattern detection and Zhang's calibration method
     * Computes camera matrix K and distortion coefficients D
     */
    bool calibrateCamera(int numSamples = 20);
    
    /**
     * @brief Apply undistortion to frame using calibration parameters
     * @param src Source frame
     * @param dst Undistorted output frame
     * @return true if successful
     * 
     * Mathematical model:
     * x_distorted = x(1 + k₁r² + k₂r⁴ + k₃r⁶) + [2p₁xy + p₂(r² + 2x²)]
     * y_distorted = y(1 + k₁r² + k₂r⁴ + k₃r⁶) + [p₁(r² + 2y²) + 2p₂xy]
     */
    bool undistortFrame(const cv::Mat& src, cv::Mat& dst);
    
    /**
     * @brief Get camera intrinsic matrix K
     * @return 3x3 camera matrix
     * 
     * K = [fx  0  cx]
     *     [ 0 fy  cy]
     *     [ 0  0   1]
     */
    cv::Mat getCameraMatrix() const;
    
    /**
     * @brief Get distortion coefficients
     * @return Vector [k₁, k₂, p₁, p₂, k₃]
     */
    cv::Mat getDistortionCoefficients() const;
    
    /**
     * @brief Adjust camera parameters dynamically
     * @param param Parameter name (brightness, contrast, exposure, etc.)
     * @param value New value
     * @return true if adjustment successful
     */
    bool adjustParameter(const std::string& param, double value);
    
    /**
     * @brief Enable/disable automatic white balance
     * @param enable true to enable AWB
     * @return true if successful
     */
    bool setAutoWhiteBalance(bool enable);
    
    /**
     * @brief Apply histogram equalization for contrast enhancement
     * @param src Source frame
     * @param dst Enhanced output frame
     * 
     * Uses CLAHE (Contrast Limited Adaptive Histogram Equalization):
     * Prevents over-amplification of noise by clipping histogram
     */
    void enhanceContrast(const cv::Mat& src, cv::Mat& dst);
    
    /**
     * @brief Check if camera is open and ready
     * @return true if camera is operational
     */
    bool isOpen() const;
    
    /**
     * @brief Check if capture thread is running
     * @return true if capturing
     */
    bool isCapturing() const;
    
    /**
     * @brief Get current FPS (actual capture rate)
     * @return Frames per second
     */
    double getCurrentFPS() const;
    
    /**
     * @brief Get camera configuration
     * @return Current configuration
     */
    const CameraConfig& getConfig() const;
    
    /**
     * @brief Get frame buffer size
     * @return Number of frames in buffer
     */
    size_t getBufferSize() const;
    
    /**
     * @brief Release camera and cleanup resources
     */
    void release();
    
    /**
     * @brief Reset camera (release and reinitialize)
     * @return true if reset successful
     */
    bool reset();

private:
    // Camera capture object
    std::unique_ptr<cv::VideoCapture> camera_;
    
    // Configuration
    CameraConfig config_;
    
    // Frame buffer (circular buffer implementation)
    std::vector<cv::Mat> frameBuffer_;
    size_t bufferHead_;
    size_t bufferTail_;
    std::mutex bufferMutex_;
    
    // Calibration data
    cv::Mat cameraMatrix_;        // K: 3x3 intrinsic matrix
    cv::Mat distortionCoeffs_;    // [k₁, k₂, p₁, p₂, k₃]
    bool isCalibrated_;
    
    // Thread management
    std::unique_ptr<std::thread> captureThread_;
    std::atomic<bool> isRunning_;
    std::atomic<bool> shouldStop_;
    
    // Performance metrics
    std::chrono::high_resolution_clock::time_point lastFrameTime_;
    double currentFPS_;
    std::mutex fpsMutex_;
    
    // Frame counter
    std::atomic<uint64_t> frameCount_;
    
    /**
     * @brief Background capture thread function
     * 
     * Continuously captures frames and adds to circular buffer
     * Implements producer pattern with mutex-protected buffer
     */
    void captureThreadFunction();
    
    /**
     * @brief Add frame to circular buffer
     * @param frame Frame to add
     * 
     * Thread-safe circular buffer implementation:
     * head = (head + 1) % bufferSize
     */
    void addFrameToBuffer(const cv::Mat& frame);
    
    /**
     * @brief Get latest frame from buffer
     * @param frame Output frame
     * @return true if frame available
     */
    bool getLatestFrameFromBuffer(cv::Mat& frame);
    
    /**
     * @brief Update FPS calculation
     * 
     * Uses exponential moving average:
     * FPS_new = α * FPS_current + (1-α) * FPS_previous
     * where α = 0.1 (smoothing factor)
     */
    void updateFPS();
    
    /**
     * @brief Initialize camera properties
     * @return true if successful
     */
    bool setCameraProperties();
    
    /**
     * @brief Validate frame for processing
     * @param frame Frame to validate
     * @return true if frame is valid (non-empty, correct type)
     */
    bool validateFrame(const cv::Mat& frame) const;
    
    /**
     * @brief Compute Laplacian variance for sharpness metric
     * @param frame Input frame (grayscale)
     * @return Variance of Laplacian
     * 
     * Laplacian kernel:
     * [ 0  1  0]
     * [ 1 -4  1]
     * [ 0  1  0]
     * 
     * Sharpness = Var(L * I)
     */
    double computeLaplacianVariance(const cv::Mat& frame);
};

} // namespace Core
} // namespace MotionTracking

#endif // CAMERA_MANAGER_H
