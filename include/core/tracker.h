#ifndef TRACKER_H
#define TRACKER_H

#include "core/camera_manager.h"
#include "core/motion_detector.h"
#include "core/frame_processor.h"
#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include <string>
#include <map>
#include <queue>
#include <chrono>

// Forward declarations for neural network modules
namespace MotionTracking {
namespace NN { class FeedforwardNN; }
namespace DL { class CNN; class LSTM; }
namespace RL { class DQN; }
namespace Math { class KalmanFilter; }
}

namespace MotionTracking {
namespace Core {

/**
 * @brief Tracking algorithm type
 */
enum class TrackingAlgorithm {
    CENTROID,           // Simple centroid-based tracking
    KALMAN,             // Kalman filter tracking
    CORRELATION,        // Template correlation tracking
    DEEP_SORT,          // Deep SORT (CNN + Kalman)
    HYBRID_RL          // Reinforcement learning enhanced
};

/**
 * @brief Tracking state enumeration
 */
enum class TrackingState {
    TENTATIVE,          // New track, not yet confirmed
    CONFIRMED,          // Track confirmed, actively tracking
    LOST,               // Track temporarily lost
    DELETED             // Track permanently deleted
};

/**
 * @brief Track object structure
 * 
 * Represents a tracked object with state, history, and predictions
 */
struct Track {
    int id;                                 // Unique track ID
    TrackingState state;                    // Current tracking state
    
    // Spatial information
    cv::Rect bbox;                          // Current bounding box
    cv::Point2f centroid;                   // Current centroid
    cv::Point2f predictedCentroid;          // Predicted next position
    
    // Motion model
    cv::Point2f velocity;                   // Current velocity (vx, vy)
    cv::Point2f acceleration;               // Current acceleration (ax, ay)
    double speed;                           // Speed = ||v||
    double heading;                         // Direction in radians
    
    // State vector for Kalman filter
    // x = [x, y, vx, vy, ax, ay]ᵀ
    cv::Mat stateVector;                    // 6×1 state vector
    cv::Mat covarianceMatrix;               // 6×6 covariance matrix
    
    // Feature information
    std::vector<float> appearance;          // CNN appearance features
    cv::Mat templateImage;                  // Template for correlation
    std::vector<cv::Point2f> keypoints;     // Tracked keypoints
    
    // Temporal information
    std::vector<cv::Point2f> trajectory;    // Historical positions
    std::vector<cv::Rect> bboxHistory;      // Historical bounding boxes
    int age;                                // Frames since creation
    int hitStreak;                          // Consecutive successful detections
    int timeSinceUpdate;                    // Frames since last update
    
    // Confidence and quality metrics
    double confidence;                      // Overall tracking confidence [0,1]
    double iouScore;                        // IoU with detection
    double appearanceSimilarity;            // Appearance feature similarity
    double motionConsistency;               // Motion model consistency
    
    // Association information
    int lastDetectionId;                    // ID of last matched detection
    double associationCost;                 // Cost of last association
    
    Track()
        : id(-1)
        , state(TrackingState::TENTATIVE)
        , speed(0.0)
        , heading(0.0)
        , age(0)
        , hitStreak(0)
        , timeSinceUpdate(0)
        , confidence(0.0)
        , iouScore(0.0)
        , appearanceSimilarity(0.0)
        , motionConsistency(0.0)
        , lastDetectionId(-1)
        , associationCost(0.0)
    {}
};

/**
 * @brief Tracker configuration
 */
struct TrackerConfig {
    TrackingAlgorithm algorithm;
    
    // Tracking parameters
    int maxAge;                     // Max frames to keep lost track
    int minHits;                    // Min hits to confirm track
    double iouThreshold;            // IoU threshold for matching
    double maxDistance;             // Max distance for centroid matching
    
    // Kalman filter parameters
    double processNoise;            // Process noise covariance
    double measurementNoise;        // Measurement noise covariance
    
    // Feature parameters
    bool useAppearance;             // Use appearance features
    bool useMotionModel;            // Use motion prediction
    int trajectoryLength;           // Max trajectory history length
    
    // RL parameters
    bool useRL;                     // Use reinforcement learning
    double rlExplorationRate;       // Epsilon for ε-greedy
    
    TrackerConfig()
        : algorithm(TrackingAlgorithm::KALMAN)
        , maxAge(30)
        , minHits(3)
        , iouThreshold(0.3)
        , maxDistance(50.0)
        , processNoise(1e-2)
        , measurementNoise(1e-1)
        , useAppearance(true)
        , useMotionModel(true)
        , trajectoryLength(50)
        , useRL(false)
        , rlExplorationRate(0.1)
    {}
};

/**
 * @brief Tracking statistics
 */
struct TrackingStatistics {
    int activeTracks;               // Number of active tracks
    int confirmedTracks;            // Number of confirmed tracks
    int lostTracks;                 // Number of lost tracks
    int totalTracksCreated;         // Total tracks created
    
    double averageTrackAge;         // Average age of active tracks
    double averageConfidence;       // Average tracking confidence
    double trackingSuccess;         // Success rate [0,1]
    
    std::chrono::microseconds processingTime;
    double fps;                     // Tracking FPS
    
    TrackingStatistics()
        : activeTracks(0)
        , confirmedTracks(0)
        , lostTracks(0)
        , totalTracksCreated(0)
        , averageTrackAge(0.0)
        , averageConfidence(0.0)
        , trackingSuccess(0.0)
        , processingTime(0)
        , fps(0.0)
    {}
};

/**
 * @brief Main Tracker Class
 * 
 * Coordinates all tracking components:
 * - Camera management
 * - Motion detection
 * - Frame processing
 * - Neural network inference
 * - Kalman filtering
 * - Data association (Hungarian algorithm)
 * - Reinforcement learning for adaptive tracking
 * 
 * Mathematical Foundation:
 * 
 * 1. Kalman Filter State Update:
 *    Prediction:
 *      x̂ₖ|ₖ₋₁ = Fₖx̂ₖ₋₁|ₖ₋₁ + Bₖuₖ
 *      Pₖ|ₖ₋₁ = FₖPₖ₋₁|ₖ₋₁Fₖᵀ + Qₖ
 *    Update:
 *      Kₖ = Pₖ|ₖ₋₁Hₖᵀ(HₖPₖ|ₖ₋₁Hₖᵀ + Rₖ)⁻¹
 *      x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + Kₖ(zₖ - Hₖx̂ₖ|ₖ₋₁)
 *      Pₖ|ₖ = (I - KₖHₖ)Pₖ|ₖ₋₁
 * 
 * 2. IoU (Intersection over Union):
 *    IoU = Area(B₁ ∩ B₂) / Area(B₁ ∪ B₂)
 * 
 * 3. Hungarian Algorithm Cost:
 *    min Σᵢ C[i, π(i)]
 *    where π is permutation of assignments
 * 
 * 4. Mahalanobis Distance:
 *    D² = (x - μ)ᵀΣ⁻¹(x - μ)
 */
class Tracker {
public:
    /**
     * @brief Constructor
     * @param config Tracker configuration
     */
    explicit Tracker(const TrackerConfig& config = TrackerConfig());
    
    /**
     * @brief Destructor
     */
    ~Tracker();
    
    /**
     * @brief Initialize tracker
     * @param cameraConfig Camera configuration
     * @return true if successful
     */
    bool initialize(const CameraConfig& cameraConfig = CameraConfig());
    
    /**
     * @brief Update tracking with new frame
     * @param frame Input frame (optional, uses camera if null)
     * @return true if update successful
     */
    bool update(const cv::Mat& frame = cv::Mat());
    
    /**
     * @brief Get all active tracks
     * @return Vector of active tracks
     */
    std::vector<Track> getActiveTracks() const;
    
    /**
     * @brief Get track by ID
     * @param id Track ID
     * @return Track object (null if not found)
     */
    Track* getTrackById(int id);
    
    /**
     * @brief Process detections and update tracks
     * @param detections Detected motion blobs
     * 
     * Pipeline:
     * 1. Predict track states (Kalman)
     * 2. Compute association cost matrix
     * 3. Solve assignment problem (Hungarian)
     * 4. Update matched tracks
     * 5. Create new tracks for unmatched detections
     * 6. Delete old tracks
     */
    void processDetections(const std::vector<MotionBlob>& detections);
    
    /**
     * @brief Predict track positions using motion model
     * 
     * Constant velocity model:
     * x(t+1) = x(t) + vₓ·Δt
     * y(t+1) = y(t) + vᵧ·Δt
     * 
     * Constant acceleration model:
     * x(t+1) = x(t) + vₓ·Δt + ½aₓ·Δt²
     * v(t+1) = v(t) + a·Δt
     */
    void predictTracks();
    
    /**
     * @brief Compute association cost matrix
     * @param detections Current detections
     * @param costMatrix Output cost matrix [tracks × detections]
     * 
     * Cost combines:
     * - Spatial distance (Euclidean/Mahalanobis)
     * - IoU overlap
     * - Appearance similarity (CNN features)
     * - Motion consistency
     */
    void computeCostMatrix(const std::vector<MotionBlob>& detections,
                          cv::Mat& costMatrix);
    
    /**
     * @brief Solve data association using Hungarian algorithm
     * @param costMatrix Cost matrix
     * @param assignments Output assignment pairs (track_idx, det_idx)
     * @param unmatchedTracks Output unmatched track indices
     * @param unmatchedDetections Output unmatched detection indices
     * 
     * Solves optimal assignment problem:
     * minimize Σᵢ C[i, π(i)]
     */
    void solveAssignment(const cv::Mat& costMatrix,
                        std::vector<std::pair<int, int>>& assignments,
                        std::vector<int>& unmatchedTracks,
                        std::vector<int>& unmatchedDetections);
    
    /**
     * @brief Update track with matched detection
     * @param track Track to update
     * @param detection Matched detection
     * @param frame Current frame for feature extraction
     */
    void updateTrack(Track& track, const MotionBlob& detection, const cv::Mat& frame);
    
    /**
     * @brief Create new track from detection
     * @param detection Detection to create track from
     * @param frame Current frame
     * @return New track
     */
    Track createTrack(const MotionBlob& detection, const cv::Mat& frame);
    
    /**
     * @brief Delete old and lost tracks
     * 
     * Deletes tracks if:
     * - Time since update > maxAge
     * - Confidence < threshold
     */
    void deleteOldTracks();
    
    /**
     * @brief Extract appearance features using CNN
     * @param frame Input frame
     * @param bbox Region of interest
     * @param features Output feature vector
     * @return true if successful
     */
    bool extractAppearanceFeatures(const cv::Mat& frame,
                                   const cv::Rect& bbox,
                                   std::vector<float>& features);
    
    /**
     * @brief Compute IoU between two bounding boxes
     * @param box1 First bounding box
     * @param box2 Second bounding box
     * @return IoU score [0, 1]
     * 
     * IoU = Area(B₁ ∩ B₂) / Area(B₁ ∪ B₂)
     */
    double computeIoU(const cv::Rect& box1, const cv::Rect& box2) const;
    
    /**
     * @brief Compute cosine similarity between feature vectors
     * @param features1 First feature vector
     * @param features2 Second feature vector
     * @return Similarity score [0, 1]
     * 
     * Cosine similarity: cos(θ) = (a·b)/(||a||·||b||)
     */
    double computeCosineSimilarity(const std::vector<float>& features1,
                                   const std::vector<float>& features2) const;
    
    /**
     * @brief Compute Mahalanobis distance
     * @param x Point vector
     * @param mean Mean vector
     * @param covariance Covariance matrix
     * @return Mahalanobis distance
     * 
     * D² = (x - μ)ᵀΣ⁻¹(x - μ)
     */
    double computeMahalanobisDistance(const cv::Mat& x,
                                     const cv::Mat& mean,
                                     const cv::Mat& covariance) const;
    
    /**
     * @brief Initialize Kalman filter for track
     * @param track Track to initialize
     * @param initialPosition Initial position
     * @param initialVelocity Initial velocity
     * 
     * State vector: x = [x, y, vx, vy, ax, ay]ᵀ
     * 
     * State transition matrix F (constant acceleration):
     * F = [1  0  Δt  0  ½Δt²   0  ]
     *     [0  1   0  Δt   0   ½Δt²]
     *     [0  0   1   0   Δt    0 ]
     *     [0  0   0   1    0   Δt ]
     *     [0  0   0   0    1    0 ]
     *     [0  0   0   0    0    1 ]
     */
    void initializeKalmanFilter(Track& track,
                               const cv::Point2f& initialPosition,
                               const cv::Point2f& initialVelocity = cv::Point2f(0, 0));
    
    /**
     * @brief Predict next state using Kalman filter
     * @param track Track to predict
     * @return Predicted state
     */
    cv::Mat kalmanPredict(Track& track);
    
    /**
     * @brief Update Kalman filter with measurement
     * @param track Track to update
     * @param measurement Measurement vector [x, y]ᵀ
     */
    void kalmanUpdate(Track& track, const cv::Mat& measurement);
    
    /**
     * @brief Use RL agent to decide tracking action
     * @param track Current track
     * @param detections Available detections
     * @return Optimal action (detection index or -1 for no match)
     * 
     * RL State: [position, velocity, appearance, motion_consistency]
     * RL Action: {match_det_0, match_det_1, ..., no_match}
     * RL Reward: tracking_accuracy - false_positive_penalty
     */
    int reinforcementLearningAction(const Track& track,
                                   const std::vector<MotionBlob>& detections);
    
    /**
     * @brief Train RL agent with experience
     * @param state Current state
     * @param action Taken action
     * @param reward Received reward
     * @param nextState Next state
     */
    void trainRLAgent(const std::vector<float>& state,
                     int action,
                     double reward,
                     const std::vector<float>& nextState);
    
    /**
     * @brief Compute tracking statistics
     * @return Statistics structure
     */
    TrackingStatistics getStatistics() const;
    
    /**
     * @brief Visualize tracking results
     * @param frame Input frame
     * @param visualization Output visualization
     * @param drawTrajectories Draw track trajectories
     * @param drawPredictions Draw predicted positions
     * @param drawIds Draw track IDs
     */
    void visualize(const cv::Mat& frame,
                  cv::Mat& visualization,
                  bool drawTrajectories = true,
                  bool drawPredictions = true,
                  bool drawIds = true);
    
    /**
     * @brief Get current frame
     * @return Current frame
     */
    cv::Mat getCurrentFrame() const;
    
    /**
     * @brief Get motion detection result
     * @return Motion detection result
     */
    MotionDetectionResult getMotionResult() const;
    
    /**
     * @brief Get processed frame data
     * @return Processed frame
     */
    ProcessedFrame getProcessedFrame() const;
    
    /**
     * @brief Set tracker configuration
     * @param config New configuration
     */
    void setConfig(const TrackerConfig& config);
    
    /**
     * @brief Get tracker configuration
     * @return Current configuration
     */
    TrackerConfig getConfig() const;
    
    /**
     * @brief Reset tracker (clear all tracks)
     */
    void reset();
    
    /**
     * @brief Start tracking
     * @return true if started successfully
     */
    bool start();
    
    /**
     * @brief Stop tracking
     */
    void stop();
    
    /**
     * @brief Check if tracker is running
     * @return true if running
     */
    bool isRunning() const;
    
    /**
     * @brief Save tracking results to file
     * @param filename Output filename
     * @param format Format (csv, json, xml)
     * @return true if successful
     */
    bool saveResults(const std::string& filename, const std::string& format = "csv");
    
    /**
     * @brief Load tracking configuration from file
     * @param filename Configuration file
     * @return true if successful
     */
    bool loadConfig(const std::string& filename);

private:
    // Core components
    std::unique_ptr<CameraManager> cameraManager_;
    std::unique_ptr<MotionDetector> motionDetector_;
    std::unique_ptr<FrameProcessor> frameProcessor_;
    
    // Neural network components
    std::unique_ptr<NN::FeedforwardNN> featureNN_;
    std::unique_ptr<DL::CNN> appearanceCNN_;
    std::unique_ptr<DL::LSTM> temporalLSTM_;
    std::unique_ptr<RL::DQN> rlAgent_;
    
    // Configuration
    TrackerConfig config_;
    
    // Tracking state
    std::vector<Track> tracks_;
    int nextTrackId_;
    bool initialized_;
    bool running_;
    
    // Current frame data
    cv::Mat currentFrame_;
    MotionDetectionResult motionResult_;
    ProcessedFrame processedFrame_;
    
    // Statistics
    TrackingStatistics stats_;
    uint64_t frameCount_;
    std::chrono::high_resolution_clock::time_point lastUpdateTime_;
    
    // Tracking history for RL
    struct Experience {
        std::vector<float> state;
        int action;
        double reward;
        std::vector<float> nextState;
    };
    std::queue<Experience> replayBuffer_;
    const size_t maxBufferSize_ = 10000;
    
    /**
     * @brief Initialize neural networks
     * @return true if successful
     */
    bool initializeNeuralNetworks();
    
    /**
     * @brief Compute tracking reward for RL
     * @param track Track being evaluated
     * @param matched Whether track was matched
     * @return Reward value
     */
    double computeTrackingReward(const Track& track, bool matched) const;
    
    /**
     * @brief Extract state vector for RL
     * @param track Track to extract state from
     * @param detections Available detections
     * @return State vector
     */
    std::vector<float> extractRLState(const Track& track,
                                     const std::vector<MotionBlob>& detections) const;
    
    /**
     * @brief Update statistics
     */
    void updateStatistics();
    
    /**
     * @brief Validate track
     * @param track Track to validate
     * @return true if valid
     */
    bool validateTrack(const Track& track) const;
};

} // namespace Core
} // namespace MotionTracking

#endif // TRACKER_H
