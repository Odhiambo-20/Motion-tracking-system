#ifndef MOTION_DETECTOR_H
#define MOTION_DETECTOR_H

#include <opencv2/opencv.hpp>
#include <opencv2/video/background_segm.hpp>
#include <vector>
#include <memory>
#include <chrono>

namespace MotionTracking {
namespace Core {

/**
 * @brief Background subtraction method enumeration
 */
enum class BackgroundSubtractionMethod {
    MOG2,           // Mixture of Gaussians 2 (adaptive)
    KNN,            // K-Nearest Neighbors
    CNT,            // Counting-based
    FRAME_DIFF,     // Simple frame differencing
    RUNNING_AVG     // Running average
};

/**
 * @brief Motion detection algorithm type
 */
enum class MotionDetectionAlgorithm {
    BACKGROUND_SUBTRACTION,  // Background/foreground segmentation
    TEMPORAL_DIFFERENCING,   // Consecutive frame differencing
    OPTICAL_FLOW,            // Optical flow magnitude thresholding
    HYBRID                   // Combination of methods
};

/**
 * @brief Background subtraction parameters
 */
struct BackgroundSubtractionParams {
    BackgroundSubtractionMethod method;
    int history;                    // Number of frames for learning
    double varThreshold;            // Threshold on Mahalanobis distance
    bool detectShadows;             // Detect and mark shadows
    double learningRate;            // Learning rate (0 = no learning, 1 = full)
    int nmixtures;                  // Number of Gaussian mixtures (MOG2)
    double backgroundRatio;         // Background ratio threshold
    
    BackgroundSubtractionParams()
        : method(BackgroundSubtractionMethod::MOG2)
        , history(500)
        , varThreshold(16.0)
        , detectShadows(true)
        , learningRate(-1.0)  // Automatic
        , nmixtures(5)
        , backgroundRatio(0.9)
    {}
};

/**
 * @brief Motion blob structure
 * 
 * Represents a detected motion region with properties
 */
struct MotionBlob {
    cv::Rect boundingBox;           // Bounding rectangle
    cv::Point2f centroid;           // Center of mass (x̄, ȳ)
    double area;                    // Blob area in pixels
    double perimeter;               // Blob perimeter
    std::vector<cv::Point> contour; // Contour points
    cv::Moments moments;            // Statistical moments
    
    // Motion properties
    cv::Point2f velocity;           // Estimated velocity (vx, vy)
    double speed;                   // Speed = ||v|| = √(vx² + vy²)
    double direction;               // Direction = atan2(vy, vx)
    
    // Tracking properties
    int trackId;                    // Unique tracking ID
    int age;                        // Number of frames tracked
    double confidence;              // Detection confidence [0, 1]
    
    // Shape descriptors
    double circularity;             // 4π·Area/Perimeter²
    double aspectRatio;             // Width/Height
    double extent;                  // Area/BoundingBoxArea
    double solidity;                // Area/ConvexHullArea
    
    MotionBlob()
        : area(0.0)
        , perimeter(0.0)
        , speed(0.0)
        , direction(0.0)
        , trackId(-1)
        , age(0)
        , confidence(0.0)
        , circularity(0.0)
        , aspectRatio(0.0)
        , extent(0.0)
        , solidity(0.0)
    {}
};

/**
 * @brief Motion detection result
 */
struct MotionDetectionResult {
    cv::Mat foregroundMask;             // Binary foreground mask
    cv::Mat motionMagnitude;            // Motion magnitude map
    std::vector<MotionBlob> blobs;      // Detected motion blobs
    
    bool motionDetected;                // Overall motion flag
    double motionScore;                 // Motion score [0, 1]
    cv::Point2f motionCenter;           // Center of motion activity
    
    uint64_t frameNumber;               // Frame number
    std::chrono::microseconds processingTime;
    
    MotionDetectionResult()
        : motionDetected(false)
        , motionScore(0.0)
        , frameNumber(0)
        , processingTime(0)
    {}
};

/**
 * @brief Motion statistics for analysis
 */
struct MotionStatistics {
    double averageMotion;           // Mean motion magnitude
    double maxMotion;               // Maximum motion magnitude
    double motionVariance;          // Variance of motion
    double motionEntropy;           // Entropy of motion distribution
    
    int numBlobs;                   // Number of motion blobs
    double totalMotionArea;         // Total area of motion (pixels)
    double motionDensity;           // Motion pixels / total pixels
    
    cv::Point2f dominantDirection;  // Dominant motion direction
    double directionConfidence;     // Confidence in direction
    
    MotionStatistics()
        : averageMotion(0.0)
        , maxMotion(0.0)
        , motionVariance(0.0)
        , motionEntropy(0.0)
        , numBlobs(0)
        , totalMotionArea(0.0)
        , motionDensity(0.0)
        , directionConfidence(0.0)
    {}
};

/**
 * @brief Motion Detector Class
 * 
 * Detects and analyzes motion in video frames using various algorithms:
 * - Background subtraction (MOG2, KNN)
 * - Temporal frame differencing
 * - Optical flow analysis
 * - Blob detection and tracking
 * 
 * Mathematical Foundation:
 * 
 * 1. Background Model (Mixture of Gaussians):
 *    P(x) = Σᵢ wᵢ·N(x; μᵢ, σᵢ²)
 *    where wᵢ are mixture weights, N is Gaussian distribution
 * 
 * 2. Mahalanobis Distance:
 *    D² = (x - μ)ᵀΣ⁻¹(x - μ)
 *    Pixel classified as foreground if D² > threshold
 * 
 * 3. Image Moments (for centroid):
 *    M_pq = ΣΣ x^p y^q I(x,y)
 *    Centroid: x̄ = M₁₀/M₀₀, ȳ = M₀₁/M₀₀
 * 
 * 4. Circularity:
 *    C = 4π·Area/Perimeter²
 *    Perfect circle: C = 1
 * 
 * 5. Shannon Entropy:
 *    H = -Σ p(i) log₂ p(i)
 *    Measures randomness in motion distribution
 */
class MotionDetector {
public:
    /**
     * @brief Constructor
     * @param algorithm Motion detection algorithm to use
     */
    explicit MotionDetector(MotionDetectionAlgorithm algorithm = 
                           MotionDetectionAlgorithm::BACKGROUND_SUBTRACTION);
    
    /**
     * @brief Destructor
     */
    ~MotionDetector();
    
    /**
     * @brief Initialize motion detector
     * @param frameSize Initial frame size
     * @return true if initialization successful
     */
    bool initialize(const cv::Size& frameSize);
    
    /**
     * @brief Detect motion in a frame
     * @param frame Input frame
     * @param result Output motion detection result
     * @return true if detection successful
     */
    bool detectMotion(const cv::Mat& frame, MotionDetectionResult& result);
    
    /**
     * @brief Update background model with new frame
     * @param frame Input frame
     * @param learningRate Learning rate (0 = no learning, 1 = full update)
     * @return true if update successful
     * 
     * MOG2 Update:
     * wᵢ(t) = (1-α)wᵢ(t-1) + α·Mᵢ(t)
     * μᵢ(t) = (1-ρ)μᵢ(t-1) + ρ·xₜ
     * σᵢ²(t) = (1-ρ)σᵢ²(t-1) + ρ·(xₜ-μᵢ)²
     */
    bool updateBackground(const cv::Mat& frame, double learningRate = -1.0);
    
    /**
     * @brief Get foreground mask using background subtraction
     * @param frame Input frame
     * @param mask Output binary mask (255 = foreground, 0 = background)
     * @return true if successful
     */
    bool getForegroundMask(const cv::Mat& frame, cv::Mat& mask);
    
    /**
     * @brief Detect motion blobs in foreground mask
     * @param mask Binary foreground mask
     * @param blobs Output detected blobs
     * @param minArea Minimum blob area (pixels)
     * @param maxArea Maximum blob area (pixels)
     * @return true if successful
     * 
     * Blob detection pipeline:
     * 1. Morphological operations (opening/closing)
     * 2. Connected components analysis
     * 3. Contour extraction
     * 4. Feature computation
     */
    bool detectBlobs(const cv::Mat& mask,
                    std::vector<MotionBlob>& blobs,
                    double minArea = 100.0,
                    double maxArea = 50000.0);
    
    /**
     * @brief Compute blob features and descriptors
     * @param blob Input/output blob
     * @param mask Binary mask for moment computation
     * 
     * Computes:
     * - Centroid: (x̄, ȳ) = (M₁₀/M₀₀, M₀₁/M₀₀)
     * - Circularity: 4πA/P²
     * - Aspect ratio: width/height
     * - Extent: Area/BoundingBoxArea
     * - Solidity: Area/ConvexHullArea
     */
    void computeBlobFeatures(MotionBlob& blob, const cv::Mat& mask);
    
    /**
     * @brief Compute motion statistics from detection result
     * @param result Motion detection result
     * @param stats Output statistics
     * 
     * Statistical measures:
     * - Mean: μ = (1/N)Σᵢ xᵢ
     * - Variance: σ² = (1/N)Σᵢ(xᵢ-μ)²
     * - Entropy: H = -Σ p(i)log₂p(i)
     */
    void computeMotionStatistics(const MotionDetectionResult& result,
                                MotionStatistics& stats);
    
    /**
     * @brief Perform temporal frame differencing
     * @param prevFrame Previous frame
     * @param currFrame Current frame
     * @param diffMask Output difference mask
     * @param threshold Difference threshold (0-255)
     * @return true if successful
     * 
     * Frame difference: D(x,y) = |I₂(x,y) - I₁(x,y)|
     * Binary mask: M(x,y) = 1 if D(x,y) > T, else 0
     */
    bool frameDifference(const cv::Mat& prevFrame,
                        const cv::Mat& currFrame,
                        cv::Mat& diffMask,
                        double threshold = 25.0);
    
    /**
     * @brief Three-frame differencing for better motion detection
     * @param frame1 Frame at t-1
     * @param frame2 Frame at t
     * @param frame3 Frame at t+1
     * @param motionMask Output motion mask
     * @param threshold Threshold value
     * @return true if successful
     * 
     * Three-frame difference:
     * D₁ = |I(t) - I(t-1)|
     * D₂ = |I(t+1) - I(t)|
     * M = D₁ AND D₂ (pixel-wise)
     */
    bool threeFrameDifference(const cv::Mat& frame1,
                             const cv::Mat& frame2,
                             const cv::Mat& frame3,
                             cv::Mat& motionMask,
                             double threshold = 25.0);
    
    /**
     * @brief Apply morphological noise reduction
     * @param mask Input binary mask
     * @param cleaned Output cleaned mask
     * @param kernelSize Morphological kernel size
     * 
     * Operations:
     * 1. Opening: removes small noise (A ⊖ B) ⊕ B
     * 2. Closing: fills small holes (A ⊕ B) ⊖ B
     */
    void morphologicalCleanup(const cv::Mat& mask,
                             cv::Mat& cleaned,
                             int kernelSize = 5);
    
    /**
     * @brief Track blobs across frames using Hungarian algorithm
     * @param previousBlobs Blobs from previous frame
     * @param currentBlobs Blobs from current frame
     * @param maxDistance Maximum distance for matching (pixels)
     * 
     * Cost matrix: C[i,j] = ||centroidᵢ - centroidⱼ||²
     * Assignment: minimize Σ C[i, π(i)]
     */
    void trackBlobs(const std::vector<MotionBlob>& previousBlobs,
                   std::vector<MotionBlob>& currentBlobs,
                   double maxDistance = 50.0);
    
    /**
     * @brief Compute optical flow magnitude for motion detection
     * @param prevFrame Previous frame
     * @param currFrame Current frame
     * @param magnitude Output flow magnitude
     * @return true if successful
     * 
     * Flow magnitude: M(x,y) = √(u² + v²)
     * where (u,v) is optical flow vector
     */
    bool computeFlowMagnitude(const cv::Mat& prevFrame,
                             const cv::Mat& currFrame,
                             cv::Mat& magnitude);
    
    /**
     * @brief Compute motion energy image (MEI)
     * @param frames Sequence of binary motion masks
     * @param mei Output motion energy image
     * 
     * MEI: E(x,y) = Σₜ D(x,y,t)
     * where D is binary difference image at time t
     */
    void computeMotionEnergyImage(const std::vector<cv::Mat>& frames,
                                 cv::Mat& mei);
    
    /**
     * @brief Compute motion history image (MHI)
     * @param frames Sequence of frames
     * @param mhi Output motion history image
     * @param duration Temporal duration
     * 
     * MHI: H(x,y,t) = τ if D(x,y,t) = 1
     *                  max(0, H(x,y,t-1)-1) otherwise
     */
    void computeMotionHistoryImage(const std::vector<cv::Mat>& frames,
                                  cv::Mat& mhi,
                                  double duration = 1.0);
    
    /**
     * @brief Apply adaptive thresholding to motion magnitude
     * @param magnitude Motion magnitude image
     * @param mask Output binary mask
     * @param adaptiveMethod Adaptive method (MEAN or GAUSSIAN)
     * 
     * Adaptive threshold:
     * T(x,y) = μ_local(x,y) - C
     * where μ_local is local neighborhood mean/weighted mean
     */
    bool adaptiveThreshold(const cv::Mat& magnitude,
                          cv::Mat& mask,
                          int adaptiveMethod = cv::ADAPTIVE_THRESH_GAUSSIAN_C);
    
    /**
     * @brief Set background subtraction parameters
     * @param params Parameters structure
     */
    void setBackgroundParams(const BackgroundSubtractionParams& params);
    
    /**
     * @brief Get current background model
     * @param background Output background image
     * @return true if background available
     */
    bool getBackgroundModel(cv::Mat& background);
    
    /**
     * @brief Reset background model
     */
    void resetBackground();
    
    /**
     * @brief Set minimum motion threshold
     * @param threshold Threshold value (0-255)
     */
    void setMotionThreshold(double threshold);
    
    /**
     * @brief Enable/disable shadow detection
     * @param enable true to detect shadows
     */
    void setShadowDetection(bool enable);
    
    /**
     * @brief Visualize motion detection result
     * @param frame Original frame
     * @param result Motion detection result
     * @param visualization Output visualization
     * @param drawContours Draw blob contours
     * @param drawCentroids Draw centroids
     * @param drawBoundingBoxes Draw bounding boxes
     */
    void visualizeMotion(const cv::Mat& frame,
                        const MotionDetectionResult& result,
                        cv::Mat& visualization,
                        bool drawContours = true,
                        bool drawCentroids = true,
                        bool drawBoundingBoxes = true);
    
    /**
     * @brief Get detection algorithm type
     * @return Current algorithm
     */
    MotionDetectionAlgorithm getAlgorithm() const;
    
    /**
     * @brief Set detection algorithm
     * @param algorithm Algorithm to use
     */
    void setAlgorithm(MotionDetectionAlgorithm algorithm);
    
    /**
     * @brief Check if detector is initialized
     * @return true if initialized
     */
    bool isInitialized() const;

private:
    // Background subtraction objects
    cv::Ptr<cv::BackgroundSubtractorMOG2> mog2_;
    cv::Ptr<cv::BackgroundSubtractorKNN> knn_;
    
    // Detection parameters
    MotionDetectionAlgorithm algorithm_;
    BackgroundSubtractionParams bgParams_;
    
    // State variables
    cv::Mat previousFrame_;
    cv::Mat previousMask_;
    std::vector<MotionBlob> previousBlobs_;
    
    bool initialized_;
    cv::Size frameSize_;
    uint64_t frameCount_;
    
    // Motion threshold
    double motionThreshold_;
    
    // Tracking state
    int nextTrackId_;
    std::map<int, int> trackAges_;
    
    /**
     * @brief Initialize background subtractor
     * @return true if successful
     */
    bool initializeBackgroundSubtractor();
    
    /**
     * @brief Compute centroid from moments
     * @param m Image moments
     * @return Centroid point
     * 
     * Centroid: (x̄, ȳ) = (M₁₀/M₀₀, M₀₁/M₀₀)
     */
    cv::Point2f computeCentroid(const cv::Moments& m) const;
    
    /**
     * @brief Compute distance between two blobs
     * @param blob1 First blob
     * @param blob2 Second blob
     * @return Euclidean distance between centroids
     * 
     * Distance: d = √((x₁-x₂)² + (y₁-y₂)²)
     */
    double computeBlobDistance(const MotionBlob& blob1, const MotionBlob& blob2) const;
    
    /**
     * @brief Compute circularity of contour
     * @param contour Input contour
     * @return Circularity value [0, 1]
     * 
     * Circularity: C = 4π·A/P²
     */
    double computeCircularity(const std::vector<cv::Point>& contour) const;
    
    /**
     * @brief Compute Shannon entropy of image
     * @param image Input image
     * @return Entropy in bits
     * 
     * H = -Σᵢ p(i)log₂p(i)
     */
    double computeEntropy(const cv::Mat& image) const;
    
    /**
     * @brief Validate frame
     * @param frame Frame to validate
     * @return true if valid
     */
    bool validateFrame(const cv::Mat& frame) const;
};

} // namespace Core
} // namespace MotionTracking

#endif // MOTION_DETECTOR_H
