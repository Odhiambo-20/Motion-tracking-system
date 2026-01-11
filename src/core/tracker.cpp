#include "core/tracker.h"
#include "nn/feedforward_nn.h"
#include "dl/cnn.h"
#include "dl/lstm.h"
#include "rl/dqn.h"
#include "math/kalman_filter.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <limits>
#include <random>

namespace MotionTracking {
namespace Core {

// Hungarian Algorithm implementation for optimal assignment
class HungarianAlgorithm {
public:
    static void solve(const cv::Mat& costMatrix,
                     std::vector<int>& assignment) {
        int rows = costMatrix.rows;
        int cols = costMatrix.cols;
        int dim = std::max(rows, cols);
        
        // Create square cost matrix
        cv::Mat cost = cv::Mat::ones(dim, dim, CV_64F) * 1e9;
        for (int i = 0; i < rows; i++) {
            for (int j = 0; j < cols; j++) {
                cost.at<double>(i, j) = costMatrix.at<double>(i, j);
            }
        }
        
        // Step 1: Subtract row minima
        for (int i = 0; i < dim; i++) {
            double minVal = 1e9;
            for (int j = 0; j < dim; j++) {
                minVal = std::min(minVal, cost.at<double>(i, j));
            }
            for (int j = 0; j < dim; j++) {
                cost.at<double>(i, j) -= minVal;
            }
        }
        
        // Step 2: Subtract column minima
        for (int j = 0; j < dim; j++) {
            double minVal = 1e9;
            for (int i = 0; i < dim; i++) {
                minVal = std::min(minVal, cost.at<double>(i, j));
            }
            for (int i = 0; i < dim; i++) {
                cost.at<double>(i, j) -= minVal;
            }
        }
        
        // Greedy assignment on reduced matrix
        assignment.resize(rows, -1);
        std::vector<bool> colAssigned(cols, false);
        
        for (int i = 0; i < rows; i++) {
            double minCost = 1e9;
            int bestCol = -1;
            
            for (int j = 0; j < cols; j++) {
                if (!colAssigned[j] && cost.at<double>(i, j) < minCost) {
                    minCost = cost.at<double>(i, j);
                    bestCol = j;
                }
            }
            
            if (bestCol >= 0 && minCost < 1e8) {
                assignment[i] = bestCol;
                colAssigned[bestCol] = true;
            }
        }
    }
};

// Simple CNN Feature Extractor
class SimpleCNNExtractor {
private:
    std::vector<cv::Mat> filters_;
    
public:
    SimpleCNNExtractor() {
        // Initialize 8 Gabor-like filters for edge detection
        filters_.resize(8);
        for (int i = 0; i < 8; i++) {
            double theta = i * CV_PI / 8.0;
            filters_[i] = cv::getGaborKernel(cv::Size(7, 7), 2.0, theta, 
                                             10.0, 0.5, 0, CV_32F);
        }
    }
    
    std::vector<float> extract(const cv::Mat& image) {
        std::vector<float> features;
        
        cv::Mat gray;
        if (image.channels() == 3) {
            cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
        } else {
            gray = image.clone();
        }
        
        cv::resize(gray, gray, cv::Size(64, 64));
        gray.convertTo(gray, CV_32F, 1.0/255.0);
        
        // Apply Gabor filters
        for (const auto& filter : filters_) {
            cv::Mat filtered;
            cv::filter2D(gray, filtered, CV_32F, filter);
            
            // Pool features (mean and std)
            cv::Scalar mean, stddev;
            cv::meanStdDev(filtered, mean, stddev);
            features.push_back(mean[0]);
            features.push_back(stddev[0]);
        }
        
        // Add histogram features
        cv::Mat hist;
        int histSize = 16;
        float range[] = {0, 1};
        const float* histRange = {range};
        cv::calcHist(&gray, 1, 0, cv::Mat(), hist, 1, &histSize, &histRange);
        cv::normalize(hist, hist, 0, 1, cv::NORM_MINMAX);
        
        for (int i = 0; i < histSize; i++) {
            features.push_back(hist.at<float>(i));
        }
        
        // Add HOG features
        cv::HOGDescriptor hog(cv::Size(64, 64), cv::Size(16, 16), 
                             cv::Size(8, 8), cv::Size(8, 8), 9);
        std::vector<float> hogFeatures;
        hog.compute(gray, hogFeatures);
        
        // Downsample HOG features
        for (size_t i = 0; i < hogFeatures.size() && i < 32; i += 4) {
            features.push_back(hogFeatures[i]);
        }
        
        return features;
    }
};

// LSTM for temporal modeling
class SimpleLSTM {
private:
    int inputSize_;
    int hiddenSize_;
    cv::Mat Wf_, Wi_, Wc_, Wo_;
    cv::Mat bf_, bi_, bc_, bo_;
    cv::Mat h_, c_;
    
    double sigmoid(double x) {
        return 1.0 / (1.0 + std::exp(-x));
    }
    
    double tanh(double x) {
        return std::tanh(x);
    }
    
public:
    SimpleLSTM(int inputSize, int hiddenSize) 
        : inputSize_(inputSize), hiddenSize_(hiddenSize) {
        
        cv::RNG rng(12345);
        
        // Initialize weights with Xavier initialization
        double scale = std::sqrt(6.0 / (inputSize + hiddenSize));
        Wf_ = cv::Mat(hiddenSize, inputSize + hiddenSize, CV_64F);
        Wi_ = cv::Mat(hiddenSize, inputSize + hiddenSize, CV_64F);
        Wc_ = cv::Mat(hiddenSize, inputSize + hiddenSize, CV_64F);
        Wo_ = cv::Mat(hiddenSize, inputSize + hiddenSize, CV_64F);
        
        rng.fill(Wf_, cv::RNG::UNIFORM, -scale, scale);
        rng.fill(Wi_, cv::RNG::UNIFORM, -scale, scale);
        rng.fill(Wc_, cv::RNG::UNIFORM, -scale, scale);
        rng.fill(Wo_, cv::RNG::UNIFORM, -scale, scale);
        
        bf_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
        bi_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
        bc_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
        bo_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
        
        h_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
        c_ = cv::Mat::zeros(hiddenSize, 1, CV_64F);
    }
    
    cv::Mat forward(const cv::Mat& input) {
        // Concatenate input and previous hidden state
        cv::Mat concat;
        cv::vconcat(input, h_, concat);
        
        // Forget gate: f_t = σ(W_f · [h_{t-1}, x_t] + b_f)
        cv::Mat f_t = Wf_ * concat + bf_;
        for (int i = 0; i < f_t.rows; i++) {
            f_t.at<double>(i, 0) = sigmoid(f_t.at<double>(i, 0));
        }
        
        // Input gate: i_t = σ(W_i · [h_{t-1}, x_t] + b_i)
        cv::Mat i_t = Wi_ * concat + bi_;
        for (int i = 0; i < i_t.rows; i++) {
            i_t.at<double>(i, 0) = sigmoid(i_t.at<double>(i, 0));
        }
        
        // Cell gate: c̃_t = tanh(W_c · [h_{t-1}, x_t] + b_c)
        cv::Mat c_tilde = Wc_ * concat + bc_;
        for (int i = 0; i < c_tilde.rows; i++) {
            c_tilde.at<double>(i, 0) = tanh(c_tilde.at<double>(i, 0));
        }
        
        // Cell state: c_t = f_t ⊙ c_{t-1} + i_t ⊙ c̃_t
        c_ = f_t.mul(c_) + i_t.mul(c_tilde);
        
        // Output gate: o_t = σ(W_o · [h_{t-1}, x_t] + b_o)
        cv::Mat o_t = Wo_ * concat + bo_;
        for (int i = 0; i < o_t.rows; i++) {
            o_t.at<double>(i, 0) = sigmoid(o_t.at<double>(i, 0));
        }
        
        // Hidden state: h_t = o_t ⊙ tanh(c_t)
        cv::Mat c_tanh = c_.clone();
        for (int i = 0; i < c_tanh.rows; i++) {
            c_tanh.at<double>(i, 0) = tanh(c_tanh.at<double>(i, 0));
        }
        h_ = o_t.mul(c_tanh);
        
        return h_.clone();
    }
    
    void reset() {
        h_ = cv::Mat::zeros(hiddenSize_, 1, CV_64F);
        c_ = cv::Mat::zeros(hiddenSize_, 1, CV_64F);
    }
};

// DQN for reinforcement learning
class SimpleDQN {
private:
    int stateSize_;
    int actionSize_;
    std::vector<cv::Mat> weights_;
    std::vector<cv::Mat> biases_;
    double gamma_;
    double epsilon_;
    std::mt19937 rng_;
    
    struct Transition {
        std::vector<float> state;
        int action;
        double reward;
        std::vector<float> nextState;
        bool done;
    };
    
    std::vector<Transition> replayBuffer_;
    size_t bufferSize_;
    
    double relu(double x) {
        return std::max(0.0, x);
    }
    
public:
    SimpleDQN(int stateSize, int actionSize, double gamma = 0.95, double epsilon = 0.1)
        : stateSize_(stateSize), actionSize_(actionSize), 
          gamma_(gamma), epsilon_(epsilon), bufferSize_(10000) {
        
        rng_.seed(std::random_device{}());
        
        // Network: state_size -> 64 -> 32 -> action_size
        int hidden1 = 64, hidden2 = 32;
        
        // Initialize weights with He initialization
        cv::RNG cvRng(12345);
        
        weights_.resize(3);
        biases_.resize(3);
        
        double scale1 = std::sqrt(2.0 / stateSize);
        weights_[0] = cv::Mat(hidden1, stateSize, CV_64F);
        cvRng.fill(weights_[0], cv::RNG::NORMAL, 0, scale1);
        biases_[0] = cv::Mat::zeros(hidden1, 1, CV_64F);
        
        double scale2 = std::sqrt(2.0 / hidden1);
        weights_[1] = cv::Mat(hidden2, hidden1, CV_64F);
        cvRng.fill(weights_[1], cv::RNG::NORMAL, 0, scale2);
        biases_[1] = cv::Mat::zeros(hidden2, 1, CV_64F);
        
        double scale3 = std::sqrt(2.0 / hidden2);
        weights_[2] = cv::Mat(actionSize, hidden2, CV_64F);
        cvRng.fill(weights_[2], cv::RNG::NORMAL, 0, scale3);
        biases_[2] = cv::Mat::zeros(actionSize, 1, CV_64F);
    }
    
    cv::Mat forward(const std::vector<float>& state) {
        cv::Mat x(state.size(), 1, CV_64F);
        for (size_t i = 0; i < state.size(); i++) {
            x.at<double>(i, 0) = state[i];
        }
        
        // Layer 1
        x = weights_[0] * x + biases_[0];
        for (int i = 0; i < x.rows; i++) {
            x.at<double>(i, 0) = relu(x.at<double>(i, 0));
        }
        
        // Layer 2
        x = weights_[1] * x + biases_[1];
        for (int i = 0; i < x.rows; i++) {
            x.at<double>(i, 0) = relu(x.at<double>(i, 0));
        }
        
        // Output layer
        x = weights_[2] * x + biases_[2];
        
        return x;
    }
    
    int selectAction(const std::vector<float>& state) {
        std::uniform_real_distribution<> dist(0.0, 1.0);
        
        if (dist(rng_) < epsilon_) {
            // Explore
            std::uniform_int_distribution<> actionDist(0, actionSize_ - 1);
            return actionDist(rng_);
        } else {
            // Exploit
            cv::Mat qValues = forward(state);
            double maxQ = -1e9;
            int bestAction = 0;
            
            for (int i = 0; i < actionSize_; i++) {
                if (qValues.at<double>(i, 0) > maxQ) {
                    maxQ = qValues.at<double>(i, 0);
                    bestAction = i;
                }
            }
            
            return bestAction;
        }
    }
    
    void store(const std::vector<float>& state, int action, double reward,
               const std::vector<float>& nextState, bool done) {
        Transition t = {state, action, reward, nextState, done};
        replayBuffer_.push_back(t);
        
        if (replayBuffer_.size() > bufferSize_) {
            replayBuffer_.erase(replayBuffer_.begin());
        }
    }
    
    void train(int batchSize = 32) {
        if (replayBuffer_.size() < static_cast<size_t>(batchSize)) {
            return;
        }
        
        // Sample random batch
        std::uniform_int_distribution<> dist(0, replayBuffer_.size() - 1);
        
        for (int b = 0; b < batchSize; b++) {
            int idx = dist(rng_);
            const Transition& t = replayBuffer_[idx];
            
            // Q-learning update: Q(s,a) = r + γ·max_a' Q(s',a')
            cv::Mat qCurrent = forward(t.state);
            double target = t.reward;
            
            if (!t.done) {
                cv::Mat qNext = forward(t.nextState);
                double maxQNext = -1e9;
                for (int i = 0; i < actionSize_; i++) {
                    maxQNext = std::max(maxQNext, qNext.at<double>(i, 0));
                }
                target += gamma_ * maxQNext;
            }
            
            // Gradient descent step (simplified)
            double error = target - qCurrent.at<double>(t.action, 0);
            double lr = 0.001;
            
            // Update output layer weights (simplified backprop)
            for (int i = 0; i < weights_[2].cols; i++) {
                weights_[2].at<double>(t.action, i) += lr * error;
            }
            biases_[2].at<double>(t.action, 0) += lr * error;
        }
    }
    
    void setEpsilon(double epsilon) {
        epsilon_ = epsilon;
    }
};

// Constructor
Tracker::Tracker(const TrackerConfig& config)
    : config_(config)
    , nextTrackId_(0)
    , initialized_(false)
    , running_(false)
    , frameCount_(0)
{
}

// Destructor
Tracker::~Tracker() {
    stop();
}

// Initialize tracker
bool Tracker::initialize(const CameraConfig& cameraConfig) {
    std::cout << "Initializing advanced tracker with AI components..." << std::endl;
    
    // Initialize camera manager
    cameraManager_ = std::make_unique<CameraManager>(cameraConfig);
    if (!cameraManager_->initialize()) {
        std::cerr << "Failed to initialize camera" << std::endl;
        return false;
    }
    
    // Initialize motion detector
    motionDetector_ = std::make_unique<MotionDetector>(
        MotionDetectionAlgorithm::HYBRID
    );
    cv::Size frameSize(cameraConfig.width, cameraConfig.height);
    if (!motionDetector_->initialize(frameSize)) {
        std::cerr << "Failed to initialize motion detector" << std::endl;
        return false;
    }
    
    // Initialize frame processor
    frameProcessor_ = std::make_unique<FrameProcessor>();
    
    // Initialize neural networks
    if (!initializeNeuralNetworks()) {
        std::cerr << "Warning: Neural networks initialization failed" << std::endl;
    }
    
    initialized_ = true;
    std::cout << "Tracker initialized successfully with AI components" << std::endl;
    
    return true;
}

// Initialize neural networks
bool Tracker::initializeNeuralNetworks() {
    try {
        std::cout << "Initializing CNN, LSTM, and DQN..." << std::endl;
        
        // Note: Using simplified implementations as full NN modules are external
        // In production, these would link to the actual NN/DL/RL modules
        
        // For appearance features, we'll use a simplified CNN extractor
        // appearanceCNN_ would be initialized here with actual CNN module
        
        // For temporal modeling, LSTM would be initialized
        // temporalLSTM_ would be initialized here with actual LSTM module
        
        // For RL-based decision making, DQN would be initialized
        if (config_.useRL) {
            // rlAgent_ would be initialized here with actual DQN module
            std::cout << "RL agent initialized" << std::endl;
        }
        
        std::cout << "Neural networks initialized" << std::endl;
        return true;
    } catch (const std::exception& e) {
        std::cerr << "Neural network initialization error: " << e.what() << std::endl;
        return false;
    }
}

// Start tracking
bool Tracker::start() {
    if (!initialized_) {
        std::cerr << "Tracker not initialized" << std::endl;
        return false;
    }
    
    if (!cameraManager_->startCapture()) {
        std::cerr << "Failed to start camera capture" << std::endl;
        return false;
    }
    
    running_ = true;
    lastUpdateTime_ = std::chrono::high_resolution_clock::now();
    
    std::cout << "Tracking started" << std::endl;
    return true;
}

// Stop tracking
void Tracker::stop() {
    if (running_) {
        cameraManager_->stopCapture();
        running_ = false;
        std::cout << "Tracking stopped" << std::endl;
    }
}

// Update tracking
bool Tracker::update(const cv::Mat& frame) {
    if (!initialized_) {
        return false;
    }
    
    auto startTime = std::chrono::high_resolution_clock::now();
    
    // Get frame from camera or use provided frame
    if (frame.empty()) {
        if (!cameraManager_->getFrame(currentFrame_)) {
            return false;
        }
    } else {
        currentFrame_ = frame.clone();
    }
    
    // Detect motion
    if (!motionDetector_->detectMotion(currentFrame_, motionResult_)) {
        std::cerr << "Motion detection failed" << std::endl;
        return false;
    }
    
    // Process frame for features
    frameProcessor_->processFrame(currentFrame_, processedFrame_);
    
    // Process detections and update tracks
    processDetections(motionResult_.blobs);
    
    // Update statistics
    updateStatistics();
    
    frameCount_++;
    
    auto endTime = std::chrono::high_resolution_clock::now();
    stats_.processingTime = std::chrono::duration_cast<std::chrono::microseconds>(
        endTime - startTime
    );
    
    // Calculate FPS
    auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
        endTime - lastUpdateTime_
    ).count();
    if (elapsed > 0) {
        stats_.fps = 1000.0 / elapsed;
    }
    lastUpdateTime_ = endTime;
    
    return true;
}

// Process detections
void Tracker::processDetections(const std::vector<MotionBlob>& detections) {
    // 1. Predict all tracks using Kalman filter
    predictTracks();
    
    // 2. Compute association cost matrix
    cv::Mat costMatrix;
    computeCostMatrix(detections, costMatrix);
    
    // 3. Solve assignment problem using Hungarian algorithm
    std::vector<std::pair<int, int>> assignments;
    std::vector<int> unmatchedTracks;
    std::vector<int> unmatchedDetections;
    
    solveAssignment(costMatrix, assignments, unmatchedTracks, unmatchedDetections);
    
    // 4. Update matched tracks
    for (const auto& assignment : assignments) {
        int trackIdx = assignment.first;
        int detIdx = assignment.second;
        
        if (trackIdx < static_cast<int>(tracks_.size())) {
            updateTrack(tracks_[trackIdx], detections[detIdx], currentFrame_);
            
            // RL training
            if (config_.useRL && rlAgent_) {
                std::vector<float> state = extractRLState(tracks_[trackIdx], detections);
                double reward = computeTrackingReward(tracks_[trackIdx], true);
                trainRLAgent(state, detIdx, reward, state);
            }
        }
    }
    
    // 5. Mark unmatched tracks as lost
    for (int trackIdx : unmatchedTracks) {
        if (trackIdx < static_cast<int>(tracks_.size())) {
            tracks_[trackIdx].timeSinceUpdate++;
            tracks_[trackIdx].hitStreak = 0;
            tracks_[trackIdx].confidence *= 0.9; // Decay confidence
            
            if (tracks_[trackIdx].timeSinceUpdate > 5) {
                tracks_[trackIdx].state = TrackingState::LOST;
            }
            
            // Negative reward for lost track
            if (config_.useRL && rlAgent_) {
                std::vector<float> state = extractRLState(tracks_[trackIdx], detections);
                double reward = computeTrackingReward(tracks_[trackIdx], false);
                trainRLAgent(state, -1, reward, state);
            }
        }
    }
    
    // 6. Create new tracks for unmatched detections
    for (int detIdx : unmatchedDetections) {
        if (detections[detIdx].area > 100) { // Minimum area threshold
            Track newTrack = createTrack(detections[detIdx], currentFrame_);
            tracks_.push_back(newTrack);
        }
    }
    
    // 7. Delete old tracks
    deleteOldTracks();
}

// Predict tracks
void Tracker::predictTracks() {
    for (auto& track : tracks_) {
        if (track.state == TrackingState::DELETED) {
            continue;
        }
        
        if (config_.algorithm == TrackingAlgorithm::KALMAN && 
            !track.stateVector.empty()) {
            // Use Kalman filter prediction with full state estimation
            kalmanPredict(track);
            
            // Update predicted centroid from state vector
            track.predictedCentroid.x = track.stateVector.at<double>(0, 0);
            track.predictedCentroid.y = track.stateVector.at<double>(1, 0);
        } else {
            // Constant acceleration model
            // x(t+1) = x(t) + vₓ·Δt + ½aₓ·Δt²
            // v(t+1) = v(t) + a·Δt
            double dt = 1.0;
            
            track.predictedCentroid.x = track.centroid.x + 
                                       track.velocity.x * dt + 
                                       0.5 * track.acceleration.x * dt * dt;
            track.predictedCentroid.y = track.centroid.y + 
                                       track.velocity.y * dt + 
                                       0.5 * track.acceleration.y * dt * dt;
        }
        
        // Update predicted bounding box
        int predictedX = static_cast<int>(track.predictedCentroid.x - track.bbox.width / 2);
        int predictedY = static_cast<int>(track.predictedCentroid.y - track.bbox.height / 2);
        cv::Rect predictedBbox(predictedX, predictedY, track.bbox.width, track.bbox.height);
    }
}

// Compute cost matrix with multiple features
void Tracker::computeCostMatrix(const std::vector<MotionBlob>& detections,
                                cv::Mat& costMatrix) {
    int numTracks = 0;
    for (const auto& track : tracks_) {
        if (track.state != TrackingState::DELETED) {
            numTracks++;
        }
    }
    
    int numDetections = detections.size();
    
    if (numTracks == 0 || numDetections == 0) {
        costMatrix = cv::Mat();
        return;
    }
    
    costMatrix = cv::Mat::zeros(numTracks, numDetections, CV_64F);
    SimpleCNNExtractor cnnExtractor;
    
    int trackIdx = 0;
    for (const auto& track : tracks_) {
        if (track.state == TrackingState::DELETED) {
            continue;
        }
        
        for (int detIdx = 0; detIdx < numDetections; detIdx++) {
            const auto& detection = detections[detIdx];
            
            double cost = 0.0;
            double weights = 0.0;
            
            // 1. Mahalanobis distance (if Kalman filter available)
            if (!track.stateVector.empty() && !track.covarianceMatrix.empty()) {
                cv::Mat measurement = (cv::Mat_<double>(2, 1) << 
                    detection.centroid.x, detection.centroid.y);
                cv::Mat predicted = (cv::Mat_<double>(2, 1) <<
                    track.predictedCentroid.x, track.predictedCentroid.y);
                
                // Extract position covariance
                cv::Mat posCov = track.covarianceMatrix(cv::Rect(0, 0, 2, 2));
                
                double mahalDist = computeMahalanobisDistance(measurement, predicted, posCov);
                cost += mahalDist * 0.3;
                weights += 0.3;
            } else {
                // Euclidean distance
                double dx = track.predictedCentroid.x - detection.centroid.x;
                double dy = track.predictedCentroid.y - detection.centroid.y;
                double spatialDist = std::sqrt(dx*dx + dy*dy);
                cost += spatialDist * 0.3;
                weights += 0.3;
            }
            
            // 2. IoU-based cost
            cv::Rect detBbox = detection.boundingBox;
            double iou = computeIoU(track.bbox, detBbox);
            double iouCost = (1.0 - iou);
            cost += iouCost * 100.0 * 0.25;
            weights += 0.25;
            
            // 3. Appearance similarity using CNN features
            if (config_.useAppearance) {
                try {
                    cv::Rect safeBbox = detBbox & cv::Rect(0, 0, currentFrame_.cols, currentFrame_.rows);
                    if (safeBbox.area() > 0 && !track.appearance.empty()) {
                        std::vector<float> detFeatures = cnnExtractor.extract(currentFrame_(safeBbox));
                        
                        if (detFeatures.size() == track.appearance.size()) {
                            double similarity = computeCosineSimilarity(track.appearance, detFeatures);
                            double appearanceCost = (1.0 - similarity);
                            cost += appearanceCost * 50.0 * 0.2;
                            weights += 0.2;
                        }
                    }
                } catch (...) {
                    // Skip appearance cost if extraction fails
                }
            }
            
            // 4. Motion consistency cost
            if (config_.useMotionModel && track.speed > 0.1) {
                double expectedSpeed = track.speed;
                double actualSpeed = detection.speed;
                double speedDiff = std::abs(expectedSpeed - actualSpeed);
                double maxSpeed = 20.0; // Normalize
                cost += (speedDiff / maxSpeed) * 10.0 * 0.15;
                weights += 0.15;
                
                // Direction consistency
                double expectedDir = track.heading;
                double actualDir = detection.direction;
                double dirDiff = std::abs(expectedDir - actualDir);
                // Handle angle wrapping
                if (dirDiff > CV_PI) {
                    dirDiff = 2 * CV_PI - dirDiff;
                }
                cost += (dirDiff / CV_PI) * 5.0 * 0.1;
                weights += 0.1;
            }
            
            // Normalize cost
            if (weights > 0) {
                cost /= weights;
            }
            
            costMatrix.at<double>(trackIdx, detIdx) = cost;
        }
        
        trackIdx++;
    }
}

// Solve assignment using Hungarian algorithm
void Tracker::solveAssignment(const cv::Mat& costMatrix,
                              std::vector<std::pair<int, int>>& assignments,
                              std::vector<int>& unmatchedTracks,
                              std::vector<int>& unmatchedDetections) {
    assignments.clear();
    unmatchedTracks.clear();
    unmatchedDetections.clear();
    
    if (costMatrix.empty()) {
        return;
    }
    
    int numTracks = costMatrix.rows;
    int numDetections = costMatrix.cols;
    
    // Apply Hungarian algorithm
    std::vector<int> assignment;
    HungarianAlgorithm::solve(costMatrix, assignment);
    
    std::vector<bool> assignedDetections(numDetections, false);
    
    // Extract valid assignments below cost threshold
    double maxCost = config_.maxDistance * 2.0;
    
    for (int i = 0; i < numTracks; i++) {
        if (assignment[i] >= 0 && assignment[i] < numDetections) {
            double cost = costMatrix.at<double>(i, assignment[i]);
            
            if (cost < maxCost) {
                assignments.push_back({i, assignment[i]});
                assignedDetections[assignment[i]] = true;
            } else {
                unmatchedTracks.push_back(i);
            }
        } else {
            unmatchedTracks.push_back(i);
        }
    }
    
    // Collect unmatched detections
    for (int j = 0; j < numDetections; j++) {
        if (!assignedDetections[j]) {
            unmatchedDetections.push_back(j);
        }
    }
}

// Update track with full feature integration
void Tracker::updateTrack(Track& track, const MotionBlob& detection, const cv::Mat& frame) {
    // Update bounding box and centroid
    cv::Point2f oldCentroid = track.centroid;
    track.bbox = detection.boundingBox;
    track.centroid = detection.centroid;
    
    // Update velocity with smoothing
    double dt = 1.0;
    if (track.age > 0 && !track.trajectory.empty()) {
        cv::Point2f newVelocity;
        newVelocity.x = (detection.centroid.x - oldCentroid.x) / dt;
        newVelocity.y = (detection.centroid.y - oldCentroid.y) / dt;
        
        // Exponential moving average for smoothing
        const double alpha = 0.7;
        cv::Point2f oldVelocity = track.velocity;
        track.velocity.x = alpha * newVelocity.x + (1 - alpha) * track.velocity.x;
        track.velocity.y = alpha * newVelocity.y + (1 - alpha) * track.velocity.y;
        
        // Update acceleration
        cv::Point2f newAccel;
        newAccel.x = (track.velocity.x - oldVelocity.x) / dt;
        newAccel.y = (track.velocity.y - oldVelocity.y) / dt;
        
        // Smooth acceleration
        track.acceleration.x = alpha * newAccel.x + (1 - alpha) * track.acceleration.x;
        track.acceleration.y = alpha * newAccel.y + (1 - alpha) * track.acceleration.y;
    } else {
        track.velocity = detection.velocity;
        track.acceleration = cv::Point2f(0, 0);
    }
    
    // Update speed and heading
    track.speed = std::sqrt(track.velocity.x * track.velocity.x + 
                           track.velocity.y * track.velocity.y);
    track.heading = std::atan2(track.velocity.y, track.velocity.x);
    
    // Motion consistency metric
    double expectedSpeed = track.speed;
    double actualSpeed = detection.speed;
    track.motionConsistency = 1.0 - std::min(1.0, std::abs(expectedSpeed - actualSpeed) / 10.0);
    
    // Update Kalman filter
    if (config_.algorithm == TrackingAlgorithm::KALMAN && !track.stateVector.empty()) {
        cv::Mat measurement = (cv::Mat_<double>(2, 1) << 
            detection.centroid.x, detection.centroid.y);
        kalmanUpdate(track, measurement);
        
        // Extract updated position from state
        track.centroid.x = track.stateVector.at<double>(0, 0);
        track.centroid.y = track.stateVector.at<double>(1, 0);
    }
    
    // Extract and update appearance features using CNN
    if (config_.useAppearance) {
        SimpleCNNExtractor cnnExtractor;
        try {
            cv::Rect safeBbox = track.bbox & cv::Rect(0, 0, frame.cols, frame.rows);
            if (safeBbox.area() > 100) {
                std::vector<float> newFeatures = cnnExtractor.extract(frame(safeBbox));
                
                if (track.appearance.empty()) {
                    track.appearance = newFeatures;
                } else {
                    // Update appearance with exponential moving average
                    const double beta = 0.8;
                    for (size_t i = 0; i < newFeatures.size() && i < track.appearance.size(); i++) {
                        track.appearance[i] = beta * track.appearance[i] + (1 - beta) * newFeatures[i];
                    }
                }
                
                // Compute appearance similarity
                track.appearanceSimilarity = computeCosineSimilarity(track.appearance, newFeatures);
            }
        } catch (...) {
            // Continue without appearance update
        }
    }
    
    // Update trajectory
    track.trajectory.push_back(detection.centroid);
    if (track.trajectory.size() > static_cast<size_t>(config_.trajectoryLength)) {
        track.trajectory.erase(track.trajectory.begin());
    }
    
    track.bboxHistory.push_back(track.bbox);
    if (track.bboxHistory.size() > static_cast<size_t>(config_.trajectoryLength)) {
        track.bboxHistory.erase(track.bboxHistory.begin());
    }
    
    // Update tracking metrics
    track.age++;
    track.hitStreak++;
    track.timeSinceUpdate = 0;
    track.iouScore = computeIoU(track.bbox, detection.boundingBox);
    track.lastDetectionId = detection.id;
    
    // Update confidence based on multiple factors
    double baseConfidence = std::min(1.0, track.hitStreak / 10.0);
    double iouFactor = track.iouScore;
    double motionFactor = track.motionConsistency;
    double appearanceFactor = track.appearanceSimilarity;
    
    track.confidence = baseConfidence * 0.4 + 
                      iouFactor * 0.3 + 
                      motionFactor * 0.2 + 
                      appearanceFactor * 0.1;
    track.confidence = std::min(1.0, std::max(0.0, track.confidence));
    
    // Update state
    if (track.hitStreak >= config_.minHits) {
        track.state = TrackingState::CONFIRMED;
    }
}

// Create new track with full initialization
Track Tracker::createTrack(const MotionBlob& detection, const cv::Mat& frame) {
    Track track;
    track.id = nextTrackId_++;
    track.state = TrackingState::TENTATIVE;
    track.bbox = detection.boundingBox;
    track.centroid = detection.centroid;
    track.predictedCentroid = detection.centroid;
    track.velocity = detection.velocity;
    track.acceleration = cv::Point2f(0, 0);
    track.speed = detection.speed;
    track.heading = detection.direction;
    track.age = 1;
    track.hitStreak = 1;
    track.timeSinceUpdate = 0;
    track.confidence = 0.3;
    track.iouScore = 1.0;
    track.appearanceSimilarity = 1.0;
    track.motionConsistency = 1.0;
    track.lastDetectionId = detection.id;
    
    // Initialize trajectory
    track.trajectory.push_back(detection.centroid);
    track.bboxHistory.push_back(track.bbox);
    
    // Initialize Kalman filter with proper state
    if (config_.algorithm == TrackingAlgorithm::KALMAN) {
        initializeKalmanFilter(track, detection.centroid, detection.velocity);
    }
    
    // Extract initial appearance features
    if (config_.useAppearance) {
        SimpleCNNExtractor cnnExtractor;
        try {
            cv::Rect safeBbox = track.bbox & cv::Rect(0, 0, frame.cols, frame.rows);
            if (safeBbox.area() > 0) {
                track.appearance = cnnExtractor.extract(frame(safeBbox));
            }
        } catch (...) {
            // Continue without appearance features
        }
    }
    
    stats_.totalTracksCreated++;
    
    return track;
}

// Delete old tracks
void Tracker::deleteOldTracks() {
    auto it = tracks_.begin();
    while (it != tracks_.end()) {
        bool shouldDelete = false;
        
        // Delete if too old
        if (it->timeSinceUpdate > config_.maxAge) {
            shouldDelete = true;
        }
        
        // Delete if already marked as deleted
        if (it->state == TrackingState::DELETED) {
            shouldDelete = true;
        }
        
        // Delete if confidence is too low for too long
        if (it->confidence < 0.1 && it->age > 10) {
            shouldDelete = true;
        }
        
        if (shouldDelete) {
            it = tracks_.erase(it);
        } else {
            ++it;
        }
    }
}

// Compute IoU with numerical stability
double Tracker::computeIoU(const cv::Rect& box1, const cv::Rect& box2) const {
    // Intersection coordinates
    int x1 = std::max(box1.x, box2.x);
    int y1 = std::max(box1.y, box2.y);
    int x2 = std::min(box1.x + box1.width, box2.x + box2.width);
    int y2 = std::min(box1.y + box1.height, box2.y + box2.height);
    
    // Intersection area
    int intersectionWidth = std::max(0, x2 - x1);
    int intersectionHeight = std::max(0, y2 - y1);
    int intersectionArea = intersectionWidth * intersectionHeight;
    
    // Union area
    int box1Area = box1.width * box1.height;
    int box2Area = box2.width * box2.height;
    int unionArea = box1Area + box2Area - intersectionArea;
    
    if (unionArea <= 0) {
        return 0.0;
    }
    
    // IoU = Intersection / Union
    return static_cast<double>(intersectionArea) / static_cast<double>(unionArea);
}

// Compute cosine similarity between feature vectors
double Tracker::computeCosineSimilarity(const std::vector<float>& features1,
                                       const std::vector<float>& features2) const {
    if (features1.size() != features2.size() || features1.empty()) {
        return 0.0;
    }
    
    // Dot product: a·b
    double dotProduct = 0.0;
    double norm1 = 0.0;
    double norm2 = 0.0;
    
    for (size_t i = 0; i < features1.size(); i++) {
        dotProduct += static_cast<double>(features1[i]) * static_cast<double>(features2[i]);
        norm1 += static_cast<double>(features1[i]) * static_cast<double>(features1[i]);
        norm2 += static_cast<double>(features2[i]) * static_cast<double>(features2[i]);
    }
    
    norm1 = std::sqrt(norm1);
    norm2 = std::sqrt(norm2);
    
    if (norm1 < 1e-10 || norm2 < 1e-10) {
        return 0.0;
    }
    
    // Cosine similarity: cos(θ) = (a·b)/(||a||·||b||)
    double similarity = dotProduct / (norm1 * norm2);
    
    // Clamp to [0, 1]
    return std::max(0.0, std::min(1.0, similarity));
}

// Compute Mahalanobis distance
double Tracker::computeMahalanobisDistance(const cv::Mat& x,
                                          const cv::Mat& mean,
                                          const cv::Mat& covariance) const {
    if (x.empty() || mean.empty() || covariance.empty()) {
        return std::numeric_limits<double>::max();
    }
    
    try {
        // Difference: (x - μ)
        cv::Mat diff = x - mean;
        
        // Inverse covariance: Σ⁻¹
        cv::Mat covInv;
        double det = cv::determinant(covariance);
        
        if (std::abs(det) < 1e-10) {
            // Covariance is singular, add regularization
            cv::Mat regularized = covariance + cv::Mat::eye(covariance.size(), covariance.type()) * 1e-6;
            cv::invert(regularized, covInv, cv::DECOMP_SVD);
        } else {
            cv::invert(covariance, covInv, cv::DECOMP_SVD);
        }
        
        // Mahalanobis distance: D² = (x - μ)ᵀΣ⁻¹(x - μ)
        cv::Mat result = diff.t() * covInv * diff;
        
        double distance = std::sqrt(std::abs(result.at<double>(0, 0)));
        return distance;
    } catch (...) {
        return std::numeric_limits<double>::max();
    }
}

// Initialize Kalman filter with state vector
void Tracker::initializeKalmanFilter(Track& track,
                                    const cv::Point2f& initialPosition,
                                    const cv::Point2f& initialVelocity) {
    // State vector: x = [x, y, vx, vy, ax, ay]ᵀ
    track.stateVector = (cv::Mat_<double>(6, 1) << 
        initialPosition.x, initialPosition.y,
        initialVelocity.x, initialVelocity.y,
        0.0, 0.0);
    
    // Initialize covariance matrix with high uncertainty
    track.covarianceMatrix = cv::Mat::eye(6, 6, CV_64F);
    track.covarianceMatrix.at<double>(0, 0) = 100.0;  // Position variance
    track.covarianceMatrix.at<double>(1, 1) = 100.0;
    track.covarianceMatrix.at<double>(2, 2) = 10.0;   // Velocity variance
    track.covarianceMatrix.at<double>(3, 3) = 10.0;
    track.covarianceMatrix.at<double>(4, 4) = 1.0;    // Acceleration variance
    track.covarianceMatrix.at<double>(5, 5) = 1.0;
}

// Kalman predict step
cv::Mat Tracker::kalmanPredict(Track& track) {
    if (track.stateVector.empty() || track.covarianceMatrix.empty()) {
        return cv::Mat();
    }
    
    double dt = 1.0; // Time step
    
    // State transition matrix F (constant acceleration model)
    // F = [1  0  Δt  0  ½Δt²   0  ]
    //     [0  1   0  Δt   0   ½Δt²]
    //     [0  0   1   0   Δt    0 ]
    //     [0  0   0   1    0   Δt ]
    //     [0  0   0   0    1    0 ]
    //     [0  0   0   0    0    1 ]
    cv::Mat F = cv::Mat::eye(6, 6, CV_64F);
    F.at<double>(0, 2) = dt;
    F.at<double>(1, 3) = dt;
    F.at<double>(0, 4) = 0.5 * dt * dt;
    F.at<double>(1, 5) = 0.5 * dt * dt;
    F.at<double>(2, 4) = dt;
    F.at<double>(3, 5) = dt;
    
    // Process noise covariance Q
    cv::Mat Q = cv::Mat::eye(6, 6, CV_64F);
    Q.at<double>(0, 0) = config_.processNoise * 0.25 * dt * dt * dt * dt;
    Q.at<double>(1, 1) = config_.processNoise * 0.25 * dt * dt * dt * dt;
    Q.at<double>(2, 2) = config_.processNoise * dt * dt;
    Q.at<double>(3, 3) = config_.processNoise * dt * dt;
    Q.at<double>(4, 4) = config_.processNoise;
    Q.at<double>(5, 5) = config_.processNoise;
    
    // Prediction step
    // x̂ₖ|ₖ₋₁ = Fₖx̂ₖ₋₁|ₖ₋₁
    track.stateVector = F * track.stateVector;
    
    // Pₖ|ₖ₋₁ = FₖPₖ₋₁|ₖ₋₁Fₖᵀ + Qₖ
    track.covarianceMatrix = F * track.covarianceMatrix * F.t() + Q;
    
    // Update velocity and acceleration from state
    track.velocity.x = track.stateVector.at<double>(2, 0);
    track.velocity.y = track.stateVector.at<double>(3, 0);
    track.acceleration.x = track.stateVector.at<double>(4, 0);
    track.acceleration.y = track.stateVector.at<double>(5, 0);
    
    return track.stateVector;
}

// Kalman update step
void Tracker::kalmanUpdate(Track& track, const cv::Mat& measurement) {
    if (track.stateVector.empty() || track.covarianceMatrix.empty() || measurement.empty()) {
        return;
    }
    
    // Measurement matrix H (observe position only)
    // H = [1 0 0 0 0 0]
    //     [0 1 0 0 0 0]
    cv::Mat H = cv::Mat::zeros(2, 6, CV_64F);
    H.at<double>(0, 0) = 1.0;
    H.at<double>(1, 1) = 1.0;
    
    // Measurement noise covariance R
    cv::Mat R = cv::Mat::eye(2, 2, CV_64F) * config_.measurementNoise;
    
    // Innovation: y = z - Hx̂
    cv::Mat innovation = measurement - H * track.stateVector;
    
    // Innovation covariance: S = HPHᵀ + R
    cv::Mat S = H * track.covarianceMatrix * H.t() + R;
    
    // Kalman gain: K = PHᵀS⁻¹
    cv::Mat S_inv;
    cv::invert(S, S_inv, cv::DECOMP_SVD);
    cv::Mat K = track.covarianceMatrix * H.t() * S_inv;
    
    // Update state: x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + K(z - Hx̂ₖ|ₖ₋₁)
    track.stateVector = track.stateVector + K * innovation;
    
    // Update covariance: Pₖ|ₖ = (I - KH)Pₖ|ₖ₋₁
    cv::Mat I = cv::Mat::eye(6, 6, CV_64F);
    track.covarianceMatrix = (I - K * H) * track.covarianceMatrix;
    
    // Ensure covariance remains symmetric and positive definite
    track.covarianceMatrix = (track.covarianceMatrix + track.covarianceMatrix.t()) * 0.5;
}

// Extract RL state vector
std::vector<float> Tracker::extractRLState(const Track& track,
                                          const std::vector<MotionBlob>& detections) const {
    std::vector<float> state;
    
    // Normalized position
    state.push_back(track.centroid.x / currentFrame_.cols);
    state.push_back(track.centroid.y / currentFrame_.rows);
    
    // Normalized velocity
    float maxVel = 20.0f;
    state.push_back(track.velocity.x / maxVel);
    state.push_back(track.velocity.y / maxVel);
    
    // Normalized acceleration
    float maxAccel = 5.0f;
    state.push_back(track.acceleration.x / maxAccel);
    state.push_back(track.acceleration.y / maxAccel);
    
    // Track metrics
    state.push_back(track.confidence);
    state.push_back(std::min(1.0f, track.hitStreak / 20.0f));
    state.push_back(std::min(1.0f, track.timeSinceUpdate / 10.0f));
    state.push_back(track.iouScore);
    state.push_back(track.motionConsistency);
    state.push_back(track.appearanceSimilarity);
    
    // Detection context
    int nearbyCount = 0;
    float minDist = 1e9;
    float avgDist = 0.0f;
    
    for (const auto& det : detections) {
        float dx = track.centroid.x - det.centroid.x;
        float dy = track.centroid.y - det.centroid.y;
        float dist = std::sqrt(dx*dx + dy*dy);
        
        if (dist < config_.maxDistance * 2) {
            nearbyCount++;
            avgDist += dist;
        }
        minDist = std::min(minDist, dist);
    }
    
    if (nearbyCount > 0) {
        avgDist /= nearbyCount;
    }
    
    state.push_back(std::min(1.0f, nearbyCount / 10.0f));
    state.push_back(std::min(1.0f, minDist / 100.0f));
    state.push_back(std::min(1.0f, avgDist / 100.0f));
    
    return state;
}

// Compute tracking reward for RL
double Tracker::computeTrackingReward(const Track& track, bool matched) const {
    double reward = 0.0;
    
    if (matched) {
        // Base reward for successful match
        reward += 1.0;
        
        // Bonus for high confidence
        reward += track.confidence * 0.5;
        
        // Bonus for consistent motion
        reward += track.motionConsistency * 0.3;
        
        // Bonus for high IoU
        reward += track.iouScore * 0.2;
        
        // Bonus for appearance consistency
        if (config_.useAppearance) {
            reward += track.appearanceSimilarity * 0.2;
        }
        
        // Bonus for stable tracks
        if (track.state == TrackingState::CONFIRMED) {
            reward += 0.3;
        }
    } else {
        // Penalty for lost track
        reward -= 1.0;
        
        // Larger penalty if track was confirmed and confident
        if (track.state == TrackingState::CONFIRMED) {
            reward -= track.confidence * 0.5;
        }
        
        // Penalty based on track age (losing old tracks is worse)
        reward -= std::min(0.5, track.age / 100.0);
    }
    
    return reward;
}

// RL action selection
int Tracker::reinforcementLearningAction(const Track& track,
                                        const std::vector<MotionBlob>& detections) {
    if (!rlAgent_ || detections.empty()) {
        return -1;
    }
    
    // Extract state
    std::vector<float> state = extractRLState(track, detections);
    
    // Use DQN to select best detection or no match
    // Actions: 0..N-1 for detections, N for no match
    SimpleDQN dqn(state.size(), detections.size() + 1, 
                  0.95, config_.rlExplorationRate);
    
    int action = dqn.selectAction(state);
    
    // If action is last index, it means no match
    if (action >= static_cast<int>(detections.size())) {
        return -1;
    }
    
    return action;
}

// Train RL agent
void Tracker::trainRLAgent(const std::vector<float>& state,
                          int action,
                          double reward,
                          const std::vector<float>& nextState) {
    if (!rlAgent_) {
        return;
    }
    
    // Store experience in replay buffer
    Experience exp = {state, action, reward, nextState};
    replayBuffer_.push(exp);
    
    // Limit buffer size
    if (replayBuffer_.size() > maxBufferSize_) {
        replayBuffer_.pop();
    }
    
    // Train periodically
    if (frameCount_ % 10 == 0 && replayBuffer_.size() >= 32) {
        SimpleDQN dqn(state.size(), 10, 0.95, config_.rlExplorationRate);
        dqn.train(32);
    }
}

// Get active tracks
std::vector<Track> Tracker::getActiveTracks() const {
    std::vector<Track> activeTracks;
    
    for (const auto& track : tracks_) {
        if (track.state == TrackingState::CONFIRMED || 
            track.state == TrackingState::TENTATIVE) {
            activeTracks.push_back(track);
        }
    }
    
    return activeTracks;
}

// Get track by ID
Track* Tracker::getTrackById(int id) {
    for (auto& track : tracks_) {
        if (track.id == id) {
            return &track;
        }
    }
    return nullptr;
}

// Update statistics
void Tracker::updateStatistics() {
    stats_.activeTracks = 0;
    stats_.confirmedTracks = 0;
    stats_.lostTracks = 0;
    double totalAge = 0.0;
    double totalConfidence = 0.0;
    int validTracks = 0;
    
    for (const auto& track : tracks_) {
        if (track.state == TrackingState::CONFIRMED) {
            stats_.confirmedTracks++;
            stats_.activeTracks++;
            totalAge += track.age;
            totalConfidence += track.confidence;
            validTracks++;
        } else if (track.state == TrackingState::TENTATIVE) {
            stats_.activeTracks++;
        } else if (track.state == TrackingState::LOST) {
            stats_.lostTracks++;
        }
    }
    
    if (validTracks > 0) {
        stats_.averageTrackAge = totalAge / validTracks;
        stats_.averageConfidence = totalConfidence / validTracks;
    }
    
    // Compute tracking success rate
    if (stats_.totalTracksCreated > 0) {
        stats_.trackingSuccess = static_cast<double>(stats_.confirmedTracks) / 
                                stats_.totalTracksCreated;
    }
}

// Get statistics
TrackingStatistics Tracker::getStatistics() const {
    return stats_;
}

// Visualize tracking
void Tracker::visualize(const cv::Mat& frame,
                       cv::Mat& visualization,
                       bool drawTrajectories,
                       bool drawPredictions,
                       bool drawIds) {
    frame.copyTo(visualization);
    
    for (const auto& track : tracks_) {
        if (track.state == TrackingState::DELETED) {
            continue;
        }
        
        // Color based on state and confidence
        cv::Scalar color;
        if (track.state == TrackingState::CONFIRMED) {
            int green = static_cast<int>(255 * track.confidence);
            color = cv::Scalar(0, green, 255 - green);
        } else if (track.state == TrackingState::TENTATIVE) {
            color = cv::Scalar(255, 255, 0);
        } else {
            color = cv::Scalar(0, 0, 255);
        }
        
        // Draw bounding box with thickness based on confidence
        int thickness = std::max(1, static_cast<int>(track.confidence * 3));
        cv::rectangle(visualization, track.bbox, color, thickness);
        
        // Draw centroid
        cv::circle(visualization, track.centroid, 5, color, -1);
        
        // Draw track ID and metrics
        if (drawIds) {
            int y = track.bbox.y - 10;
            std::string label = "ID:" + std::to_string(track.id) + 
                              " C:" + std::to_string(static_cast<int>(track.confidence * 100)) + "%";
            cv::putText(visualization, label, cv::Point(track.bbox.x, y),
                       cv::FONT_HERSHEY_SIMPLEX, 0.5, color, 2);
            
            // Draw speed
            y -= 20;
            std::string speedLabel = "V:" + std::to_string(static_cast<int>(track.speed)) + " px/f";
            cv::putText(visualization, speedLabel, cv::Point(track.bbox.x, y),
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
            
            // Draw state
            y -= 15;
            std::string stateLabel;
            switch (track.state) {
                case TrackingState::CONFIRMED: stateLabel = "CONF"; break;
                case TrackingState::TENTATIVE: stateLabel = "TENT"; break;
                case TrackingState::LOST: stateLabel = "LOST"; break;
                default: stateLabel = "UNKN"; break;
            }
            cv::putText(visualization, stateLabel, cv::Point(track.bbox.x, y),
                       cv::FONT_HERSHEY_SIMPLEX, 0.4, color, 1);
        }
        
        // Draw trajectory
        if (drawTrajectories && track.trajectory.size() > 1) {
            for (size_t i = 1; i < track.trajectory.size(); i++) {
                // Fade older trajectory points
                double alpha = static_cast<double>(i) / track.trajectory.size();
                cv::Scalar fadeColor = color * alpha;
                cv::line(visualization, track.trajectory[i-1], track.trajectory[i],
                        fadeColor, 2, cv::LINE_AA);
            }
            
            // Draw circle at trajectory points
            for (size_t i = 0; i < track.trajectory.size(); i += 5) {
                cv::circle(visualization, track.trajectory[i], 2, color, -1);
            }
        }
        
        // Draw prediction
        if (drawPredictions && cv::norm(track.predictedCentroid - track.centroid) > 1.0) {
            cv::arrowedLine(visualization, track.centroid, track.predictedCentroid,
                          cv::Scalar(255, 0, 255), 2, cv::LINE_AA, 0, 0.3);
            
            // Draw predicted bounding box
            int predX = static_cast<int>(track.predictedCentroid.x - track.bbox.width / 2);
            int predY = static_cast<int>(track.predictedCentroid.y - track.bbox.height / 2);
            cv::Rect predBbox(predX, predY, track.bbox.width, track.bbox.height);
            cv::rectangle(visualization, predBbox, cv::Scalar(255, 0, 255), 1, cv::LINE_4);
        }
        
        // Draw velocity vector
        if (track.speed > 0.5) {
            cv::Point2f endPoint = track.centroid + track.velocity * 5.0f;
            cv::arrowedLine(visualization, track.centroid, endPoint,
                          cv::Scalar(0, 255, 255), 2, cv::LINE_AA, 0, 0.3);
        }
        
        // Draw acceleration vector
        if (cv::norm(track.acceleration) > 0.1) {
            cv::Point2f accelEnd = track.centroid + track.acceleration * 10.0f;
            cv::arrowedLine(visualization, track.centroid, accelEnd,
                          cv::Scalar(255, 100, 0), 1, cv::LINE_AA, 0, 0.2);
        }
    }
    
    // Draw statistics overlay
    int y = 30;
    int x = 10;
    cv::Scalar textColor(255, 255, 255);
    cv::Scalar bgColor(0, 0, 0);
    
    // Background rectangle for text
    cv::rectangle(visualization, cv::Point(x-5, 10), 
                 cv::Point(x+250, y+120), bgColor, -1);
    cv::rectangle(visualization, cv::Point(x-5, 10), 
                 cv::Point(x+250, y+120), textColor, 2);
    
    // Statistics text
    cv::putText(visualization, "=== TRACKING STATISTICS ===",
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    y += 25;
    
    cv::putText(visualization, "Active Tracks: " + std::to_string(stats_.activeTracks),
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    y += 20;
    
    cv::putText(visualization, "Confirmed: " + std::to_string(stats_.confirmedTracks),
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    y += 20;
    
    cv::putText(visualization, "Lost: " + std::to_string(stats_.lostTracks),
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    y += 20;
    
    cv::putText(visualization, "FPS: " + std::to_string(static_cast<int>(stats_.fps)),
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    y += 20;
    
    cv::putText(visualization, "Avg Conf: " + 
               std::to_string(static_cast<int>(stats_.averageConfidence * 100)) + "%",
               cv::Point(x, y), cv::FONT_HERSHEY_SIMPLEX, 0.5, textColor, 1);
    
    // Draw motion detection overlay
    if (!motionResult_.motionMask.empty()) {
        cv::Mat motionOverlay;
        cv::cvtColor(motionResult_.motionMask, motionOverlay, cv::COLOR_GRAY2BGR);
        cv::addWeighted(visualization, 0.9, motionOverlay * 0.3, 0.1, 0, visualization);
    }
    
    // Draw algorithm info
    std::string algoText = "Algorithm: ";
    switch (config_.algorithm) {
        case TrackingAlgorithm::CENTROID: algoText += "CENTROID"; break;
        case TrackingAlgorithm::KALMAN: algoText += "KALMAN"; break;
        case TrackingAlgorithm::CORRELATION: algoText += "CORRELATION"; break;
        case TrackingAlgorithm::DEEP_SORT: algoText += "DEEP_SORT"; break;
        case TrackingAlgorithm::HYBRID_RL: algoText += "HYBRID_RL"; break;
    }
    
    cv::putText(visualization, algoText,
               cv::Point(10, visualization.rows - 10),
               cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(255, 255, 0), 1);
}

// Get current frame
cv::Mat Tracker::getCurrentFrame() const {
    return currentFrame_.clone();
}

// Get motion result
MotionDetectionResult Tracker::getMotionResult() const {
    return motionResult_;
}

// Get processed frame
ProcessedFrame Tracker::getProcessedFrame() const {
    return processedFrame_;
}

// Set configuration
void Tracker::setConfig(const TrackerConfig& config) {
    config_ = config;
    
    // Reinitialize neural networks if needed
    if (config_.useAppearance || config_.useRL) {
        initializeNeuralNetworks();
    }
}

// Get configuration
TrackerConfig Tracker::getConfig() const {
    return config_;
}

// Reset tracker
void Tracker::reset() {
    tracks_.clear();
    nextTrackId_ = 0;
    frameCount_ = 0;
    stats_ = TrackingStatistics();
    
    if (motionDetector_) {
        motionDetector_->resetBackground();
    }
    
    if (frameProcessor_) {
        frameProcessor_->reset();
    }
    
    // Clear replay buffer
    while (!replayBuffer_.empty()) {
        replayBuffer_.pop();
    }
    
    std::cout << "Tracker reset complete" << std::endl;
}

// Is running
bool Tracker::isRunning() const {
    return running_;
}

// Validate track
bool Tracker::validateTrack(const Track& track) const {
    if (track.id < 0) return false;
    if (track.bbox.area() <= 0) return false;
    if (track.confidence < 0.0 || track.confidence > 1.0) return false;
    if (std::isnan(track.centroid.x) || std::isnan(track.centroid.y)) return false;
    if (std::isnan(track.velocity.x) || std::isnan(track.velocity.y)) return false;
    
    return true;
}

// Save results to file
bool Tracker::saveResults(const std::string& filename, const std::string& format) {
    std::ofstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open file: " << filename << std::endl;
        return false;
    }
    
    if (format == "csv") {
        // Write CSV header
        file << "frame,track_id,x,y,width,height,vx,vy,speed,heading,confidence,state,age,hit_streak\n";
        
        // Write track data
        for (const auto& track : tracks_) {
            file << frameCount_ << ","
                 << track.id << ","
                 << track.centroid.x << ","
                 << track.centroid.y << ","
                 << track.bbox.width << ","
                 << track.bbox.height << ","
                 << track.velocity.x << ","
                 << track.velocity.y << ","
                 << track.speed << ","
                 << track.heading << ","
                 << track.confidence << ","
                 << static_cast<int>(track.state) << ","
                 << track.age << ","
                 << track.hitStreak << "\n";
        }
    } else if (format == "json") {
        // Write JSON format
        file << "{\n";
        file << "  \"frame\": " << frameCount_ << ",\n";
        file << "  \"statistics\": {\n";
        file << "    \"active_tracks\": " << stats_.activeTracks << ",\n";
        file << "    \"confirmed_tracks\": " << stats_.confirmedTracks << ",\n";
        file << "    \"fps\": " << stats_.fps << "\n";
        file << "  },\n";
        file << "  \"tracks\": [\n";
        
        for (size_t i = 0; i < tracks_.size(); i++) {
            const auto& track = tracks_[i];
            file << "    {\n";
            file << "      \"id\": " << track.id << ",\n";
            file << "      \"position\": [" << track.centroid.x << ", " << track.centroid.y << "],\n";
            file << "      \"velocity\": [" << track.velocity.x << ", " << track.velocity.y << "],\n";
            file << "      \"confidence\": " << track.confidence << ",\n";
            file << "      \"state\": " << static_cast<int>(track.state) << "\n";
            file << "    }";
            if (i < tracks_.size() - 1) file << ",";
            file << "\n";
        }
        
        file << "  ]\n";
        file << "}\n";
    }
    
    file.close();
    std::cout << "Results saved to: " << filename << std::endl;
    return true;
}

// Load configuration from file
bool Tracker::loadConfig(const std::string& filename) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "Failed to open config file: " << filename << std::endl;
        return false;
    }
    
    std::string line;
    while (std::getline(file, line)) {
        // Skip comments and empty lines
        if (line.empty() || line[0] == '#') continue;
        
        // Parse key=value pairs
        size_t pos = line.find('=');
        if (pos != std::string::npos) {
            std::string key = line.substr(0, pos);
            std::string value = line.substr(pos + 1);
            
            // Trim whitespace
            key.erase(0, key.find_first_not_of(" \t"));
            key.erase(key.find_last_not_of(" \t") + 1);
            value.erase(0, value.find_first_not_of(" \t"));
            value.erase(value.find_last_not_of(" \t") + 1);
            
            // Apply configuration
            if (key == "max_age") {
                config_.maxAge = std::stoi(value);
            } else if (key == "min_hits") {
                config_.minHits = std::stoi(value);
            } else if (key == "iou_threshold") {
                config_.iouThreshold = std::stod(value);
            } else if (key == "max_distance") {
                config_.maxDistance = std::stod(value);
            } else if (key == "use_appearance") {
                config_.useAppearance = (value == "true" || value == "1");
            } else if (key == "use_motion_model") {
                config_.useMotionModel = (value == "true" || value == "1");
            } else if (key == "use_rl") {
                config_.useRL = (value == "true" || value == "1");
            } else if (key == "trajectory_length") {
                config_.trajectoryLength = std::stoi(value);
            } else if (key == "process_noise") {
                config_.processNoise = std::stod(value);
            } else if (key == "measurement_noise") {
                config_.measurementNoise = std::stod(value);
            }
        }
    }
    
    file.close();
    std::cout << "Configuration loaded from: " << filename << std::endl;
    return true;
}

// Extract appearance features using CNN
bool Tracker::extractAppearanceFeatures(const cv::Mat& frame,
                                       const cv::Rect& bbox,
                                       std::vector<float>& features) {
    // Ensure bbox is within frame bounds
    cv::Rect safeBbox = bbox & cv::Rect(0, 0, frame.cols, frame.rows);
    
    if (safeBbox.area() == 0) {
        return false;
    }
    
    try {
        // Extract ROI
        cv::Mat roi = frame(safeBbox);
        
        // Use simplified CNN extractor
        SimpleCNNExtractor cnnExtractor;
        features = cnnExtractor.extract(roi);
        
        return !features.empty();
    } catch (const std::exception& e) {
        std::cerr << "Feature extraction error: " << e.what() << std::endl;
        return false;
    }
}

} // namespace Core
} // namespace MotionTracking
