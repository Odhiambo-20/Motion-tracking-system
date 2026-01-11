#ifndef FRAME_PROCESSOR_H
#define FRAME_PROCESSOR_H

#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/video.hpp>
#include <opencv2/optflow.hpp>
#include <vector>
#include <memory>
#include <string>
#include <map>

namespace MotionTracking {
namespace Core {

/**
 * @brief Optical flow parameters
 * 
 * Lucas-Kanade method parameters for dense and sparse optical flow
 */
struct OpticalFlowParams {
    int windowSize;              // Window size for flow computation
    int maxLevel;                // Number of pyramid levels
    int maxIterations;           // Maximum iterations
    double epsilon;              // Convergence threshold
    int flags;                   // Algorithm flags
    double minEigThreshold;      // Minimum eigenvalue threshold
    
    OpticalFlowParams()
        : windowSize(15)
        , maxLevel(3)
        , maxIterations(30)
        , epsilon(0.01)
        , flags(0)
        , minEigThreshold(1e-4)
    {}
};

/**
 * @brief Feature extraction parameters
 */
struct FeatureParams {
    int maxCorners;              // Maximum number of corners to detect
    double qualityLevel;         // Quality level (0-1)
    double minDistance;          // Minimum distance between corners
    int blockSize;               // Block size for corner detection
    bool useHarrisDetector;      // Use Harris detector vs. Shi-Tomasi
    double harrisK;              // Harris detector parameter
    
    FeatureParams()
        : maxCorners(500)
        , qualityLevel(0.01)
        , minDistance(10.0)
        , blockSize(3)
        , useHarrisDetector(false)
        , harrisK(0.04)
    {}
};

/**
 * @brief HOG (Histogram of Oriented Gradients) descriptor parameters
 */
struct HOGParams {
    cv::Size winSize;            // Detection window size
    cv::Size blockSize;          // Block size
    cv::Size blockStride;        // Block stride
    cv::Size cellSize;           // Cell size
    int nbins;                   // Number of histogram bins
    
    HOGParams()
        : winSize(64, 128)
        , blockSize(16, 16)
        , blockStride(8, 8)
        , cellSize(8, 8)
        , nbins(9)
    {}
};

/**
 * @brief Motion vector structure
 * 
 * Represents optical flow vector at a point
 */
struct MotionVector {
    cv::Point2f point;           // Original point position
    cv::Point2f flow;            // Flow vector (dx, dy)
    float magnitude;             // ||flow|| = √(dx² + dy²)
    float angle;                 // θ = atan2(dy, dx)
    float confidence;            // Flow confidence [0, 1]
    
    MotionVector()
        : magnitude(0.0f)
        , angle(0.0f)
        , confidence(0.0f)
    {}
};

/**
 * @brief Processed frame data structure
 * 
 * Contains all extracted features and processed information from a frame
 */
struct ProcessedFrame {
    cv::Mat originalFrame;           // Original BGR frame
    cv::Mat grayFrame;               // Grayscale version
    cv::Mat edges;                   // Canny edge detection result
    cv::Mat gradientX;               // Sobel gradient in x-direction
    cv::Mat gradientY;               // Sobel gradient in y-direction
    cv::Mat gradientMagnitude;       // ||∇I|| = √(Ix² + Iy²)
    cv::Mat gradientDirection;       // θ = atan2(Iy, Ix)
    
    std::vector<cv::Point2f> corners;        // Detected corner points
    std::vector<MotionVector> motionVectors; // Optical flow vectors
    std::vector<float> hogDescriptor;        // HOG feature vector
    
    cv::Mat opticalFlowVis;          // Optical flow visualization
    uint64_t frameNumber;            // Frame sequence number
    std::chrono::microseconds processingTime; // Processing duration
    
    ProcessedFrame() : frameNumber(0), processingTime(0) {}
};

/**
 * @brief Frame Processor Class
 * 
 * Performs comprehensive frame processing including:
 * - Edge detection (Canny, Sobel)
 * - Corner detection (Shi-Tomasi, Harris)
 * - Optical flow computation (Lucas-Kanade, Farneback)
 * - Feature extraction (HOG, SIFT, ORB)
 * - Image gradients and derivatives
 * - Frequency domain analysis
 * 
 * Mathematical Foundation:
 * - Sobel operator: Gx = [-1 0 1; -2 0 2; -1 0 1]
 * - Gradient magnitude: ||∇I|| = √(Ix² + Iy²)
 * - Optical flow: I(x,y,t) = I(x+dx, y+dy, t+dt)
 *   Taylor expansion: Ix·u + Iy·v + It = 0 (optical flow constraint)
 * - Harris corner detector: R = det(M) - k·trace(M)²
 *   where M = [Ix²  IxIy]
 *             [IxIy Iy²  ]
 */
class FrameProcessor {
public:
    /**
     * @brief Constructor
     */
    FrameProcessor();
    
    /**
     * @brief Destructor
     */
    ~FrameProcessor();
    
    /**
     * @brief Process a single frame and extract all features
     * @param frame Input frame
     * @param processedFrame Output processed frame data
     * @return true if processing successful
     */
    bool processFrame(const cv::Mat& frame, ProcessedFrame& processedFrame);
    
    /**
     * @brief Compute image gradients using Sobel operator
     * @param frame Input grayscale frame
     * @param gradX Output gradient in x-direction
     * @param gradY Output gradient in y-direction
     * @param gradMag Output gradient magnitude
     * @param gradDir Output gradient direction (radians)
     * @param ksize Sobel kernel size (1, 3, 5, 7)
     * 
     * Sobel kernels:
     * Gx = [-1 0 1]    Gy = [-1 -2 -1]
     *      [-2 0 2]         [ 0  0  0]
     *      [-1 0 1]         [ 1  2  1]
     * 
     * Magnitude: M = √(Gx² + Gy²)
     * Direction: θ = atan2(Gy, Gx)
     */
    bool computeGradients(const cv::Mat& frame, 
                         cv::Mat& gradX, 
                         cv::Mat& gradY,
                         cv::Mat& gradMag, 
                         cv::Mat& gradDir,
                         int ksize = 3);
    
    /**
     * @brief Detect edges using Canny edge detector
     * @param frame Input grayscale frame
     * @param edges Output edge map
     * @param lowThreshold Lower threshold for hysteresis
     * @param highThreshold Upper threshold for hysteresis
     * @param apertureSize Sobel aperture size
     * 
     * Algorithm steps:
     * 1. Gaussian smoothing: G(x,y) = (1/2πσ²)exp(-(x²+y²)/2σ²)
     * 2. Gradient computation: ∇I = [∂I/∂x, ∂I/∂y]
     * 3. Non-maximum suppression
     * 4. Double threshold and edge tracking by hysteresis
     */
    bool detectEdges(const cv::Mat& frame,
                    cv::Mat& edges,
                    double lowThreshold = 50.0,
                    double highThreshold = 150.0,
                    int apertureSize = 3);
    
    /**
     * @brief Detect corner features using Shi-Tomasi or Harris detector
     * @param frame Input grayscale frame
     * @param corners Output corner points
     * @param params Feature detection parameters
     * 
     * Shi-Tomasi: R = min(λ₁, λ₂) where λ are eigenvalues of M
     * Harris: R = det(M) - k·trace(M)²
     * 
     * M = Σ w(x,y)[Ix²    IxIy ]
     *              [IxIy   Iy²  ]
     */
    bool detectCorners(const cv::Mat& frame,
                      std::vector<cv::Point2f>& corners,
                      const FeatureParams& params = FeatureParams());
    
    /**
     * @brief Compute sparse optical flow using Lucas-Kanade method
     * @param prevFrame Previous grayscale frame
     * @param currFrame Current grayscale frame
     * @param prevPoints Points to track from previous frame
     * @param motionVectors Output motion vectors
     * @param params Optical flow parameters
     * 
     * Lucas-Kanade equation (per pixel in window):
     * Ix(p)·u + Iy(p)·v = -It(p)
     * 
     * Least squares solution:
     * [u] = -[ΣIx²   ΣIxIy]⁻¹ [ΣIxIt]
     * [v]    [ΣIxIy  ΣIy² ]    [ΣIyIt]
     */
    bool computeSparseOpticalFlow(const cv::Mat& prevFrame,
                                 const cv::Mat& currFrame,
                                 const std::vector<cv::Point2f>& prevPoints,
                                 std::vector<MotionVector>& motionVectors,
                                 const OpticalFlowParams& params = OpticalFlowParams());
    
    /**
     * @brief Compute dense optical flow using Farneback method
     * @param prevFrame Previous grayscale frame
     * @param currFrame Current grayscale frame
     * @param flow Output flow field (2-channel float)
     * @param pyrScale Pyramid scale
     * @param levels Number of pyramid levels
     * @param winsize Window size
     * @param iterations Number of iterations
     * @param polyN Polynomial expansion neighborhood size
     * @param polySigma Gaussian sigma for polynomial expansion
     * 
     * Polynomial expansion:
     * f(x) ≈ xᵀA₁x + b₁ᵀx + c₁ (frame 1)
     * f(x) ≈ xᵀA₂x + b₂ᵀx + c₂ (frame 2)
     * 
     * Displacement: d = (A₁ + A₂)⁻¹(b₂ - b₁)/2
     */
    bool computeDenseOpticalFlow(const cv::Mat& prevFrame,
                                const cv::Mat& currFrame,
                                cv::Mat& flow,
                                double pyrScale = 0.5,
                                int levels = 3,
                                int winsize = 15,
                                int iterations = 3,
                                int polyN = 5,
                                double polySigma = 1.2);
    
    /**
     * @brief Extract HOG (Histogram of Oriented Gradients) features
     * @param frame Input frame
     * @param descriptor Output HOG descriptor vector
     * @param params HOG parameters
     * 
     * HOG computation:
     * 1. Compute gradients: ∇I = [Ix, Iy]
     * 2. Cell histograms: quantize orientations into bins
     * 3. Block normalization: v' = v/√(||v||² + ε²)
     */
    bool extractHOGFeatures(const cv::Mat& frame,
                           std::vector<float>& descriptor,
                           const HOGParams& params = HOGParams());
    
    /**
     * @brief Extract SIFT (Scale-Invariant Feature Transform) keypoints
     * @param frame Input grayscale frame
     * @param keypoints Output SIFT keypoints
     * @param descriptors Output SIFT descriptors (128-dim vectors)
     * @param nFeatures Number of best features to retain
     * 
     * SIFT algorithm:
     * 1. Scale-space extrema detection (DoG pyramid)
     * 2. Keypoint localization and filtering
     * 3. Orientation assignment
     * 4. Descriptor generation (4×4 grid of 8-bin histograms)
     */
    bool extractSIFTFeatures(const cv::Mat& frame,
                            std::vector<cv::KeyPoint>& keypoints,
                            cv::Mat& descriptors,
                            int nFeatures = 0);
    
    /**
     * @brief Extract ORB (Oriented FAST and Rotated BRIEF) features
     * @param frame Input frame
     * @param keypoints Output ORB keypoints
     * @param descriptors Output binary descriptors
     * @param nFeatures Number of features to detect
     * 
     * ORB: Combines FAST corner detector with BRIEF descriptor
     * - Rotation invariance via intensity centroid
     * - Scale invariance via image pyramid
     */
    bool extractORBFeatures(const cv::Mat& frame,
                           std::vector<cv::KeyPoint>& keypoints,
                           cv::Mat& descriptors,
                           int nFeatures = 500);
    
    /**
     * @brief Apply morphological operations
     * @param src Source binary/grayscale image
     * @param dst Destination image
     * @param operation Morphological operation (MORPH_ERODE, MORPH_DILATE, etc.)
     * @param kernelSize Size of structuring element
     * @param kernelShape Shape (MORPH_RECT, MORPH_ELLIPSE, MORPH_CROSS)
     * 
     * Operations:
     * - Erosion: A ⊖ B = {z | Bz ⊆ A}
     * - Dilation: A ⊕ B = {z | B̂z ∩ A ≠ ∅}
     * - Opening: A ∘ B = (A ⊖ B) ⊕ B
     * - Closing: A • B = (A ⊕ B) ⊖ B
     */
    bool applyMorphology(const cv::Mat& src,
                        cv::Mat& dst,
                        int operation,
                        int kernelSize = 5,
                        int kernelShape = cv::MORPH_RECT,
                        int iterations = 1);
    
    /**
     * @brief Compute image histogram
     * @param frame Input grayscale frame
     * @param histogram Output histogram (256 bins for 8-bit image)
     * @return true if successful
     * 
     * Histogram: H(i) = #{pixels with intensity i}
     */
    bool computeHistogram(const cv::Mat& frame, cv::Mat& histogram);
    
    /**
     * @brief Normalize histogram to probability distribution
     * @param histogram Input/output histogram
     * 
     * Normalization: H'(i) = H(i) / Σⱼ H(j)
     * Properties: Σᵢ H'(i) = 1
     */
    void normalizeHistogram(cv::Mat& histogram);
    
    /**
     * @brief Apply bilateral filter for edge-preserving smoothing
     * @param src Source image
     * @param dst Destination image
     * @param d Diameter of pixel neighborhood
     * @param sigmaColor Filter sigma in color space
     * @param sigmaSpace Filter sigma in coordinate space
     * 
     * Bilateral filter:
     * BF[I]p = (1/Wp) Σq G_σs(||p-q||) · G_σr(|Ip-Iq|) · Iq
     * where Wp is normalization factor
     */
    bool applyBilateralFilter(const cv::Mat& src,
                             cv::Mat& dst,
                             int d = 9,
                             double sigmaColor = 75.0,
                             double sigmaSpace = 75.0);
    
    /**
     * @brief Apply non-maximum suppression on gradient magnitude
     * @param gradMag Gradient magnitude
     * @param gradDir Gradient direction (radians)
     * @param suppressed Output suppressed image
     * 
     * NMS: Suppress pixels that are not local maxima in gradient direction
     */
    bool nonMaximumSuppression(const cv::Mat& gradMag,
                              const cv::Mat& gradDir,
                              cv::Mat& suppressed);
    
    /**
     * @brief Visualize optical flow as color-coded image
     * @param flow Flow field (2-channel CV_32FC2)
     * @param visualization Output RGB visualization
     * 
     * HSV encoding:
     * - Hue: flow direction (0-360°)
     * - Saturation: 255 (full)
     * - Value: flow magnitude (normalized)
     */
    bool visualizeOpticalFlow(const cv::Mat& flow, cv::Mat& visualization);
    
    /**
     * @brief Draw motion vectors on image
     * @param image Input/output image
     * @param motionVectors Motion vectors to draw
     * @param color Arrow color
     * @param scale Arrow length scale factor
     */
    void drawMotionVectors(cv::Mat& image,
                          const std::vector<MotionVector>& motionVectors,
                          const cv::Scalar& color = cv::Scalar(0, 255, 0),
                          float scale = 1.0f);
    
    /**
     * @brief Apply Gaussian pyramid decomposition
     * @param frame Input frame
     * @param pyramid Output pyramid (multiple scales)
     * @param levels Number of pyramid levels
     * 
     * Level k: I_k = G * ↓(I_{k-1})
     * where G is Gaussian kernel and ↓ is downsampling
     */
    bool buildGaussianPyramid(const cv::Mat& frame,
                             std::vector<cv::Mat>& pyramid,
                             int levels = 4);
    
    /**
     * @brief Apply Laplacian pyramid decomposition
     * @param frame Input frame
     * @param pyramid Output Laplacian pyramid
     * @param levels Number of levels
     * 
     * Level k: L_k = G_k - upsample(G_{k+1})
     */
    bool buildLaplacianPyramid(const cv::Mat& frame,
                              std::vector<cv::Mat>& pyramid,
                              int levels = 4);
    
    /**
     * @brief Compute Structure Tensor (second moment matrix)
     * @param frame Input grayscale frame
     * @param M11 Output Ix² component
     * @param M12 Output IxIy component
     * @param M22 Output Iy² component
     * @param windowSize Window size for summation
     * 
     * Structure tensor:
     * M = G_σ * [Ix²   IxIy]
     *           [IxIy  Iy² ]
     */
    bool computeStructureTensor(const cv::Mat& frame,
                               cv::Mat& M11,
                               cv::Mat& M12,
                               cv::Mat& M22,
                               int windowSize = 5);
    
    /**
     * @brief Set previous frame for temporal processing
     * @param frame Previous frame
     */
    void setPreviousFrame(const cv::Mat& frame);
    
    /**
     * @brief Get previous frame
     * @return Previous frame (grayscale)
     */
    cv::Mat getPreviousFrame() const;
    
    /**
     * @brief Reset processor state
     */
    void reset();

private:
    cv::Mat previousFrame_;          // Previous frame (grayscale)
    cv::Ptr<cv::HOGDescriptor> hog_; // HOG descriptor object
    cv::Ptr<cv::SIFT> sift_;         // SIFT feature detector
    cv::Ptr<cv::ORB> orb_;           // ORB feature detector
    
    uint64_t frameCounter_;          // Frame counter
    
    /**
     * @brief Convert flow field to polar coordinates
     * @param flow Input flow (2-channel)
     * @param magnitude Output magnitude
     * @param angle Output angle
     */
    void flowToPolar(const cv::Mat& flow, cv::Mat& magnitude, cv::Mat& angle);
    
    /**
     * @brief Validate input frame
     * @param frame Frame to validate
     * @return true if valid
     */
    bool validateFrame(const cv::Mat& frame) const;
};

} // namespace Core
} // namespace MotionTracking

#endif // FRAME_PROCESSOR_H
