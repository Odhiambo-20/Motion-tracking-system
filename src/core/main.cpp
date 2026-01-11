#include "core/tracker.h"
#include "core/camera_manager.h"
#include "core/motion_detector.h"
#include "core/frame_processor.h"
#include <opencv2/opencv.hpp>
#include <iostream>
#include <string>
#include <csignal>
#include <atomic>

using namespace MotionTracking::Core;

// Global flag for graceful shutdown
std::atomic<bool> g_running(true);

// Signal handler for Ctrl+C
void signalHandler(int signal) {
    std::cout << "\nReceived interrupt signal. Shutting down gracefully..." << std::endl;
    g_running.store(false);
}

/**
 * @brief Print usage information
 */
void printUsage(const char* programName) {
    std::cout << "Usage: " << programName << " [options]\n"
              << "\nOptions:\n"
              << "  -h, --help              Show this help message\n"
              << "  -c, --camera <id>       Camera device ID (default: 0)\n"
              << "  -w, --width <pixels>    Frame width (default: 640)\n"
              << "  -h, --height <pixels>   Frame height (default: 480)\n"
              << "  -f, --fps <rate>        Target FPS (default: 30)\n"
              << "  -a, --algorithm <type>  Tracking algorithm:\n"
              << "                          0 = CENTROID\n"
              << "                          1 = KALMAN (default)\n"
              << "                          2 = CORRELATION\n"
              << "                          3 = DEEP_SORT\n"
              << "                          4 = HYBRID_RL\n"
              << "  -o, --output <file>     Save tracking results to file\n"
              << "  --config <file>         Load configuration from file\n"
              << "  --no-display            Run without GUI display\n"
              << "  --save-video <file>     Save output video to file\n"
              << std::endl;
}

/**
 * @brief Parse command line arguments
 */
bool parseArguments(int argc, char** argv, 
                   CameraConfig& cameraConfig,
                   TrackerConfig& trackerConfig,
                   std::string& outputFile,
                   std::string& configFile,
                   std::string& videoFile,
                   bool& displayEnabled) {
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        
        if (arg == "-h" || arg == "--help") {
            printUsage(argv[0]);
            return false;
        } else if (arg == "-c" || arg == "--camera") {
            if (i + 1 < argc) {
                cameraConfig.deviceId = std::stoi(argv[++i]);
            }
        } else if (arg == "-w" || arg == "--width") {
            if (i + 1 < argc) {
                cameraConfig.width = std::stoi(argv[++i]);
            }
        } else if (arg == "--height") {
            if (i + 1 < argc) {
                cameraConfig.height = std::stoi(argv[++i]);
            }
        } else if (arg == "-f" || arg == "--fps") {
            if (i + 1 < argc) {
                cameraConfig.fps = std::stod(argv[++i]);
            }
        } else if (arg == "-a" || arg == "--algorithm") {
            if (i + 1 < argc) {
                int algType = std::stoi(argv[++i]);
                trackerConfig.algorithm = static_cast<TrackingAlgorithm>(algType);
            }
        } else if (arg == "-o" || arg == "--output") {
            if (i + 1 < argc) {
                outputFile = argv[++i];
            }
        } else if (arg == "--config") {
            if (i + 1 < argc) {
                configFile = argv[++i];
            }
        } else if (arg == "--no-display") {
            displayEnabled = false;
        } else if (arg == "--save-video") {
            if (i + 1 < argc) {
                videoFile = argv[++i];
            }
        }
    }
    
    return true;
}

/**
 * @brief Display tracking statistics on console
 */
void displayStatistics(const TrackingStatistics& stats) {
    std::cout << "\r"
              << "Tracks: " << stats.activeTracks 
              << " | Confirmed: " << stats.confirmedTracks
              << " | Lost: " << stats.lostTracks
              << " | FPS: " << std::fixed << std::setprecision(1) << stats.fps
              << " | Avg Conf: " << std::setprecision(2) << stats.averageConfidence
              << "    " << std::flush;
}

/**
 * @brief Main application entry point
 */
int main(int argc, char** argv) {
    // Set up signal handler
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
    
    std::cout << "=================================================\n"
              << "  Motion Tracking System with Neural Networks\n"
              << "  Using: ANN, CNN, LSTM, Kalman Filter, RL\n"
              << "=================================================\n"
              << std::endl;
    
    // Configuration
    CameraConfig cameraConfig;
    TrackerConfig trackerConfig;
    std::string outputFile;
    std::string configFile;
    std::string videoFile;
    bool displayEnabled = true;
    
    // Parse command line arguments
    if (!parseArguments(argc, argv, cameraConfig, trackerConfig, 
                       outputFile, configFile, videoFile, displayEnabled)) {
        return 0;
    }
    
    // Create tracker
    std::cout << "Initializing tracker..." << std::endl;
    Tracker tracker(trackerConfig);
    
    // Load configuration if specified
    if (!configFile.empty()) {
        if (!tracker.loadConfig(configFile)) {
            std::cerr << "Warning: Failed to load config file" << std::endl;
        }
    }
    
    // Initialize tracker
    if (!tracker.initialize(cameraConfig)) {
        std::cerr << "Failed to initialize tracker" << std::endl;
        return -1;
    }
    
    // Start tracking
    if (!tracker.start()) {
        std::cerr << "Failed to start tracker" << std::endl;
        return -1;
    }
    
    std::cout << "\nTracking started. Press 'q' to quit, 's' to save, 'r' to reset.\n" << std::endl;
    
    // Video writer (optional)
    cv::VideoWriter videoWriter;
    if (!videoFile.empty()) {
        int fourcc = cv::VideoWriter::fourcc('M', 'J', 'P', 'G');
        videoWriter.open(videoFile, fourcc, cameraConfig.fps, 
                        cv::Size(cameraConfig.width, cameraConfig.height));
        
        if (!videoWriter.isOpened()) {
            std::cerr << "Warning: Failed to open video writer" << std::endl;
        } else {
            std::cout << "Recording video to: " << videoFile << std::endl;
        }
    }
    
    // Create windows if display enabled
    if (displayEnabled) {
        cv::namedWindow("Motion Tracking", cv::WINDOW_AUTOSIZE);
        cv::namedWindow("Motion Detection", cv::WINDOW_AUTOSIZE);
    }
    
    // Performance tracking
    auto startTime = std::chrono::high_resolution_clock::now();
    int frameCount = 0;
    
    // Main tracking loop
    while (g_running.load()) {
        // Update tracker
        if (!tracker.update()) {
            std::cerr << "Tracker update failed" << std::endl;
            break;
        }
        
        // Get current frame and results
        cv::Mat frame = tracker.getCurrentFrame();
        MotionDetectionResult motionResult = tracker.getMotionResult();
        TrackingStatistics stats = tracker.getStatistics();
        
        if (frame.empty()) {
            continue;
        }
        
        // Visualize tracking
        cv::Mat visualization;
        tracker.visualize(frame, visualization, true, true, true);
        
        // Visualize motion detection
        cv::Mat motionVis = frame.clone();
        if (!motionResult.foregroundMask.empty()) {
            // Overlay foreground mask
            cv::Mat maskColored;
            cv::cvtColor(motionResult.foregroundMask, maskColored, cv::COLOR_GRAY2BGR);
            cv::addWeighted(motionVis, 0.7, maskColored, 0.3, 0, motionVis);
        }
        
        // Draw motion blobs on motion visualization
        for (const auto& blob : motionResult.blobs) {
            cv::rectangle(motionVis, blob.boundingBox, cv::Scalar(0, 255, 0), 2);
            cv::circle(motionVis, blob.centroid, 3, cv::Scalar(0, 0, 255), -1);
        }
        
        // Save video frame if recording
        if (videoWriter.isOpened()) {
            videoWriter.write(visualization);
        }
        
        // Display frames
        if (displayEnabled) {
            cv::imshow("Motion Tracking", visualization);
            cv::imshow("Motion Detection", motionVis);
            
            // Handle keyboard input
            int key = cv::waitKey(1);
            
            if (key == 'q' || key == 27) { // 'q' or ESC
                std::cout << "\nQuitting..." << std::endl;
                break;
            } else if (key == 's') { // 's' - save results
                std::string filename = "tracking_results_" + 
                    std::to_string(std::time(nullptr)) + ".csv";
                if (tracker.saveResults(filename)) {
                    std::cout << "\nResults saved to: " << filename << std::endl;
                }
            } else if (key == 'r') { // 'r' - reset tracker
                std::cout << "\nResetting tracker..." << std::endl;
                tracker.reset();
            } else if (key == 'p') { // 'p' - pause
                std::cout << "\nPaused. Press any key to continue..." << std::endl;
                cv::waitKey(0);
            }
        }
        
        // Display statistics on console
        displayStatistics(stats);
        
        frameCount++;
        
        // Print detailed statistics every 100 frames
        if (frameCount % 100 == 0) {
            auto currentTime = std::chrono::high_resolution_clock::now();
            auto elapsed = std::chrono::duration_cast<std::chrono::seconds>(
                currentTime - startTime
            ).count();
            
            std::cout << "\n\n--- Statistics (Frame " << frameCount << ") ---\n"
                      << "Elapsed time: " << elapsed << " seconds\n"
                      << "Average FPS: " << (frameCount / static_cast<double>(elapsed)) << "\n"
                      << "Active tracks: " << stats.activeTracks << "\n"
                      << "Confirmed tracks: " << stats.confirmedTracks << "\n"
                      << "Total tracks created: " << stats.totalTracksCreated << "\n"
                      << "Average track age: " << stats.averageTrackAge << " frames\n"
                      << "Average confidence: " << (stats.averageConfidence * 100) << "%\n"
                      << "Tracking success: " << (stats.trackingSuccess * 100) << "%\n"
                      << "Processing time: " << stats.processingTime.count() << " μs\n"
                      << "----------------------------------------\n" << std::endl;
        }
    }
    
    // Clean up
    std::cout << "\n\nShutting down..." << std::endl;
    
    tracker.stop();
    
    if (videoWriter.isOpened()) {
        videoWriter.release();
        std::cout << "Video saved successfully" << std::endl;
    }
    
    // Save final results if output file specified
    if (!outputFile.empty()) {
        if (tracker.saveResults(outputFile)) {
            std::cout << "Final results saved to: " << outputFile << std::endl;
        }
    }
    
    // Destroy windows
    if (displayEnabled) {
        cv::destroyAllWindows();
    }
    
    // Print final statistics
    TrackingStatistics finalStats = tracker.getStatistics();
    auto endTime = std::chrono::high_resolution_clock::now();
    auto totalTime = std::chrono::duration_cast<std::chrono::seconds>(
        endTime - startTime
    ).count();
    
    std::cout << "\n=== Final Statistics ===\n"
              << "Total frames processed: " << frameCount << "\n"
              << "Total time: " << totalTime << " seconds\n"
              << "Average FPS: " << (frameCount / static_cast<double>(totalTime)) << "\n"
              << "Total tracks created: " << finalStats.totalTracksCreated << "\n"
              << "Final tracking success rate: " << (finalStats.trackingSuccess * 100) << "%\n"
              << "========================\n" << std::endl;
    
    std::cout << "Motion Tracking System terminated successfully." << std::endl;
    
    return 0;
}

/**
 * Mathematical Concepts Demonstrated:
 * 
 * 1. Kalman Filter State Estimation:
 *    - Prediction: x̂ₖ|ₖ₋₁ = Fₖx̂ₖ₋₁|ₖ₋₁ + Bₖuₖ
 *    - Update: x̂ₖ|ₖ = x̂ₖ|ₖ₋₁ + Kₖ(zₖ - Hₖx̂ₖ|ₖ₋₁)
 * 
 * 2. Background Subtraction (MOG2):
 *    - Mixture of Gaussians: P(x) = Σᵢ wᵢ·N(x; μᵢ, σᵢ²)
 * 
 * 3. Optical Flow (Lucas-Kanade):
 *    - Constraint: Ix·u + Iy·v = -It
 *    - Least squares: [u,v]ᵀ = -(AᵀA)⁻¹Aᵀb
 * 
 * 4. Data Association (Hungarian Algorithm):
 *    - Minimize: Σᵢ C[i, π(i)]
 * 
 * 5. Feature Extraction:
 *    - HOG: Histogram of Oriented Gradients
 *    - SIFT: Scale-Invariant Feature Transform
 *    - CNN: Deep features for appearance
 * 
 * 6. Reinforcement Learning (DQN):
 *    - Q-learning: Q(s,a) ← Q(s,a) + α[r + γ max Q(s',a') - Q(s,a)]
 *    - Policy: π(s) = argmax Q(s,a)
 * 
 * 7. Statistical Measures:
 *    - IoU: Intersection over Union
 *    - Cosine similarity: cos(θ) = (a·b)/(||a||·||b||)
 *    - Mahalanobis distance: D² = (x-μ)ᵀΣ⁻¹(x-μ)
 */
