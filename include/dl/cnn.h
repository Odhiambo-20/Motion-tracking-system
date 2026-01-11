#ifndef CNN_H
#define CNN_H

#include <opencv2/opencv.hpp>
#include <vector>
#include <memory>
#include <string>
#include <functional>
#include <random>
#include <cmath>

namespace MotionTracking {
namespace DL {

/**
 * @brief Activation function types
 */
enum class ActivationType {
    RELU,           // Rectified Linear Unit: f(x) = max(0, x)
    LEAKY_RELU,     // Leaky ReLU: f(x) = max(0.01x, x)
    SIGMOID,        // Sigmoid: f(x) = 1 / (1 + e^(-x))
    TANH,           // Hyperbolic tangent: f(x) = tanh(x)
    SOFTMAX,        // Softmax: f(x_i) = e^(x_i) / Σ e^(x_j)
    ELU,            // Exponential Linear Unit
    IDENTITY        // Identity: f(x) = x
};

/**
 * @brief Pooling types
 */
enum class PoolingType {
    MAX,            // Max pooling
    AVERAGE,        // Average pooling
    STOCHASTIC      // Stochastic pooling
};

/**
 * @brief Padding types
 */
enum class PaddingType {
    VALID,          // No padding
    SAME            // Zero padding to keep spatial dimensions
};

/**
 * @brief Layer types
 */
enum class LayerType {
    CONVOLUTIONAL,
    POOLING,
    FULLY_CONNECTED,
    DROPOUT,
    BATCH_NORM,
    FLATTEN
};

/**
 * @brief Tensor structure for multi-dimensional data
 * 
 * Represents data as 4D tensor: [batch, channels, height, width]
 * Mathematical foundation:
 * - Tensor indexing: T[b, c, h, w]
 * - Flattened index: i = b*(C*H*W) + c*(H*W) + h*W + w
 */
struct Tensor {
    std::vector<float> data;
    int batch;      // Batch size (N)
    int channels;   // Number of channels (C)
    int height;     // Height (H)
    int width;      // Width (W)
    
    Tensor() : batch(0), channels(0), height(0), width(0) {}
    
    Tensor(int b, int c, int h, int w) 
        : batch(b), channels(c), height(h), width(w) {
        data.resize(b * c * h * w, 0.0f);
    }
    
    // Access operator: T[b, c, h, w]
    float& at(int b, int c, int h, int w) {
        int idx = b * (channels * height * width) + 
                  c * (height * width) + 
                  h * width + w;
        return data[idx];
    }
    
    const float& at(int b, int c, int h, int w) const {
        int idx = b * (channels * height * width) + 
                  c * (height * width) + 
                  h * width + w;
        return data[idx];
    }
    
    // Get total size
    size_t size() const {
        return data.size();
    }
    
    // Reshape tensor
    void reshape(int b, int c, int h, int w) {
        batch = b;
        channels = c;
        height = h;
        width = w;
        data.resize(b * c * h * w, 0.0f);
    }
    
    // Fill with value
    void fill(float value) {
        std::fill(data.begin(), data.end(), value);
    }
    
    // Get slice for single sample
    Tensor slice(int batchIdx) const {
        Tensor result(1, channels, height, width);
        int offset = batchIdx * channels * height * width;
        std::copy(data.begin() + offset, 
                 data.begin() + offset + channels * height * width,
                 result.data.begin());
        return result;
    }
};

/**
 * @brief Activation function class
 * 
 * Implements various activation functions and their derivatives
 */
class Activation {
public:
    /**
     * @brief Apply activation function
     * 
     * Mathematical definitions:
     * - ReLU: f(x) = max(0, x), f'(x) = 1 if x > 0 else 0
     * - Sigmoid: f(x) = 1/(1+e^(-x)), f'(x) = f(x)(1-f(x))
     * - Tanh: f(x) = tanh(x), f'(x) = 1 - tanh²(x)
     * - Leaky ReLU: f(x) = x if x > 0 else αx, α = 0.01
     * - ELU: f(x) = x if x > 0 else α(e^x - 1)
     * - Softmax: f(x_i) = e^(x_i) / Σ_j e^(x_j)
     */
    static void apply(Tensor& input, ActivationType type);
    
    /**
     * @brief Compute derivative of activation
     */
    static void derivative(const Tensor& output, Tensor& gradient, ActivationType type);
    
private:
    static float relu(float x) { return std::max(0.0f, x); }
    static float reluDerivative(float x) { return x > 0 ? 1.0f : 0.0f; }
    
    static float leakyRelu(float x, float alpha = 0.01f) { 
        return x > 0 ? x : alpha * x; 
    }
    static float leakyReluDerivative(float x, float alpha = 0.01f) { 
        return x > 0 ? 1.0f : alpha; 
    }
    
    static float sigmoid(float x) { 
        return 1.0f / (1.0f + std::exp(-x)); 
    }
    static float sigmoidDerivative(float fx) { 
        return fx * (1.0f - fx); 
    }
    
    static float tanhActivation(float x) { 
        return std::tanh(x); 
    }
    static float tanhDerivative(float fx) { 
        return 1.0f - fx * fx; 
    }
    
    static float elu(float x, float alpha = 1.0f) {
        return x > 0 ? x : alpha * (std::exp(x) - 1);
    }
    static float eluDerivative(float x, float fx, float alpha = 1.0f) {
        return x > 0 ? 1.0f : fx + alpha;
    }
};

/**
 * @brief Base layer class
 */
class Layer {
public:
    LayerType type;
    std::string name;
    Tensor output;
    Tensor gradient;
    bool trainable;
    
    Layer(LayerType t, const std::string& n) 
        : type(t), name(n), trainable(true) {}
    
    virtual ~Layer() = default;
    
    /**
     * @brief Forward propagation
     * @param input Input tensor
     * @return Output tensor
     */
    virtual Tensor forward(const Tensor& input) = 0;
    
    /**
     * @brief Backward propagation
     * @param gradOutput Gradient from next layer
     * @return Gradient for previous layer
     */
    virtual Tensor backward(const Tensor& gradOutput) = 0;
    
    /**
     * @brief Update weights with gradients
     * @param learningRate Learning rate
     */
    virtual void updateWeights(float learningRate) {}
    
    /**
     * @brief Get number of parameters
     */
    virtual size_t getNumParameters() const { return 0; }
    
    /**
     * @brief Get output shape
     */
    virtual std::vector<int> getOutputShape() const {
        return {output.batch, output.channels, output.height, output.width};
    }
};

/**
 * @brief Convolutional Layer
 * 
 * Performs 2D convolution operation:
 * 
 * Output[b,k,i,j] = Σ_c Σ_p Σ_q Input[b,c,i+p,j+q] * Kernel[k,c,p,q] + Bias[k]
 * 
 * Where:
 * - b: batch index
 * - k: output channel (kernel index)
 * - c: input channel
 * - (i,j): spatial position in output
 * - (p,q): kernel position
 * 
 * Output dimensions:
 * H_out = (H_in + 2*padding - kernel_h) / stride + 1
 * W_out = (W_in + 2*padding - kernel_w) / stride + 1
 */
class ConvolutionalLayer : public Layer {
private:
    int inputChannels_;
    int outputChannels_;
    int kernelHeight_;
    int kernelWidth_;
    int stride_;
    int padding_;
    PaddingType paddingType_;
    ActivationType activation_;
    
    Tensor weights_;        // Shape: [outputChannels, inputChannels, kernelH, kernelW]
    Tensor biases_;         // Shape: [outputChannels]
    Tensor weightGradients_;
    Tensor biasGradients_;
    Tensor inputCache_;     // Cached input for backward pass
    
    void initializeWeights();
    void applyPadding(const Tensor& input, Tensor& padded);
    
public:
    /**
     * @brief Constructor
     * @param inChannels Number of input channels
     * @param outChannels Number of output feature maps
     * @param kernelSize Size of convolution kernel (square)
     * @param stride Stride for convolution
     * @param padding Padding size
     * @param activation Activation function type
     */
    ConvolutionalLayer(int inChannels, int outChannels, 
                      int kernelSize, int stride = 1, 
                      int padding = 0,
                      ActivationType activation = ActivationType::RELU);
    
    /**
     * @brief Forward pass
     * 
     * Computes: Y = Conv(X, W) + b
     * Then applies activation: Y = activation(Y)
     */
    Tensor forward(const Tensor& input) override;
    
    /**
     * @brief Backward pass
     * 
     * Computes gradients:
     * dL/dW = dL/dY ⊗ X (convolution)
     * dL/db = Σ dL/dY (sum over spatial dimensions)
     * dL/dX = dL/dY ⊗ rot180(W) (full convolution)
     */
    Tensor backward(const Tensor& gradOutput) override;
    
    void updateWeights(float learningRate) override;
    
    size_t getNumParameters() const override {
        return weights_.size() + biases_.size();
    }
    
    // Get weights and biases
    const Tensor& getWeights() const { return weights_; }
    const Tensor& getBiases() const { return biases_; }
    void setWeights(const Tensor& weights) { weights_ = weights; }
    void setBiases(const Tensor& biases) { biases_ = biases; }
};

/**
 * @brief Pooling Layer
 * 
 * Performs downsampling operation:
 * 
 * Max Pooling: Output[i,j] = max(Input[i*s:i*s+k, j*s:j*s+k])
 * Avg Pooling: Output[i,j] = mean(Input[i*s:i*s+k, j*s:j*s+k])
 * 
 * Where:
 * - s: stride
 * - k: kernel size
 * 
 * Output dimensions:
 * H_out = (H_in - kernel_h) / stride + 1
 * W_out = (W_in - kernel_w) / stride + 1
 */
class PoolingLayer : public Layer {
private:
    PoolingType poolingType_;
    int kernelSize_;
    int stride_;
    Tensor inputCache_;
    std::vector<std::pair<int, int>> maxIndices_; // For max pooling backward
    
public:
    /**
     * @brief Constructor
     * @param kernelSize Size of pooling window
     * @param stride Stride for pooling
     * @param type Type of pooling (MAX, AVERAGE)
     */
    PoolingLayer(int kernelSize, int stride = -1, 
                 PoolingType type = PoolingType::MAX);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    
    size_t getNumParameters() const override { return 0; }
};

/**
 * @brief Fully Connected Layer
 * 
 * Performs matrix multiplication:
 * 
 * Y = X·W + b
 * 
 * Where:
 * - X: Input [batch_size, input_size]
 * - W: Weights [input_size, output_size]
 * - b: Biases [output_size]
 * - Y: Output [batch_size, output_size]
 * 
 * Gradients:
 * dL/dW = Xᵀ·dL/dY
 * dL/db = Σ dL/dY (sum over batch)
 * dL/dX = dL/dY·Wᵀ
 */
class FullyConnectedLayer : public Layer {
private:
    int inputSize_;
    int outputSize_;
    ActivationType activation_;
    
    Tensor weights_;        // Shape: [inputSize, outputSize]
    Tensor biases_;         // Shape: [outputSize]
    Tensor weightGradients_;
    Tensor biasGradients_;
    Tensor inputCache_;
    
    void initializeWeights();
    
public:
    /**
     * @brief Constructor
     * @param inputSize Number of input features
     * @param outputSize Number of output neurons
     * @param activation Activation function
     */
    FullyConnectedLayer(int inputSize, int outputSize,
                       ActivationType activation = ActivationType::RELU);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    void updateWeights(float learningRate) override;
    
    size_t getNumParameters() const override {
        return weights_.size() + biases_.size();
    }
    
    const Tensor& getWeights() const { return weights_; }
    const Tensor& getBiases() const { return biases_; }
};

/**
 * @brief Flatten Layer
 * 
 * Reshapes input tensor from [N, C, H, W] to [N, C*H*W]
 */
class FlattenLayer : public Layer {
private:
    std::vector<int> inputShape_;
    
public:
    FlattenLayer();
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
};

/**
 * @brief Dropout Layer
 * 
 * Randomly sets elements to zero with probability p:
 * 
 * Training: Y[i] = X[i] with prob (1-p), 0 with prob p
 * Testing: Y[i] = X[i] * (1-p)
 * 
 * Prevents overfitting by forcing network redundancy
 */
class DropoutLayer : public Layer {
private:
    float dropoutRate_;
    bool training_;
    std::vector<bool> mask_;
    std::mt19937 rng_;
    
public:
    DropoutLayer(float rate = 0.5f);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    
    void setTraining(bool training) { training_ = training; }
    bool isTraining() const { return training_; }
};

/**
 * @brief Batch Normalization Layer
 * 
 * Normalizes inputs across batch:
 * 
 * μ = (1/m)Σ x_i              (batch mean)
 * σ² = (1/m)Σ(x_i - μ)²       (batch variance)
 * x̂ = (x - μ) / √(σ² + ε)    (normalize)
 * y = γ·x̂ + β                 (scale and shift)
 * 
 * Where γ and β are learnable parameters
 */
class BatchNormLayer : public Layer {
private:
    float epsilon_;
    float momentum_;
    bool training_;
    
    Tensor gamma_;          // Scale parameter
    Tensor beta_;           // Shift parameter
    Tensor runningMean_;
    Tensor runningVar_;
    
    Tensor batchMean_;
    Tensor batchVar_;
    Tensor normalized_;
    
    void initializeParameters(int numFeatures);
    
public:
    BatchNormLayer(float epsilon = 1e-5f, float momentum = 0.9f);
    
    Tensor forward(const Tensor& input) override;
    Tensor backward(const Tensor& gradOutput) override;
    void updateWeights(float learningRate) override;
    
    void setTraining(bool training) { training_ = training; }
};

/**
 * @brief CNN Network Class
 * 
 * Manages layer stack and training process
 */
class CNN {
private:
    std::vector<std::shared_ptr<Layer>> layers_;
    float learningRate_;
    int batchSize_;
    int epochs_;
    bool initialized_;
    
    // Training statistics
    std::vector<float> trainLosses_;
    std::vector<float> validationLosses_;
    std::vector<float> trainAccuracies_;
    std::vector<float> validationAccuracies_;
    
public:
    /**
     * @brief Constructor
     * @param learningRate Initial learning rate
     * @param batchSize Batch size for training
     */
    CNN(float learningRate = 0.001f, int batchSize = 32);
    
    /**
     * @brief Add layer to network
     * @param layer Shared pointer to layer
     */
    void addLayer(std::shared_ptr<Layer> layer);
    
    /**
     * @brief Build network (initialize all layers)
     * @param inputShape Input shape [channels, height, width]
     */
    void build(const std::vector<int>& inputShape);
    
    /**
     * @brief Forward pass through network
     * @param input Input tensor
     * @return Output tensor
     */
    Tensor forward(const Tensor& input);
    
    /**
     * @brief Backward pass and weight update
     * @param loss Gradient of loss w.r.t output
     */
    void backward(const Tensor& loss);
    
    /**
     * @brief Train network
     * @param trainData Training data
     * @param trainLabels Training labels
     * @param validationData Validation data (optional)
     * @param validationLabels Validation labels (optional)
     * @param epochs Number of epochs
     */
    void train(const std::vector<Tensor>& trainData,
              const std::vector<int>& trainLabels,
              const std::vector<Tensor>& validationData = {},
              const std::vector<int>& validationLabels = {},
              int epochs = 10);
    
    /**
     * @brief Predict single sample
     * @param input Input tensor
     * @return Predicted class
     */
    int predict(const Tensor& input);
    
    /**
     * @brief Predict batch
     * @param inputs Input tensors
     * @return Predicted classes
     */
    std::vector<int> predictBatch(const std::vector<Tensor>& inputs);
    
    /**
     * @brief Extract features from layer
     * @param input Input tensor
     * @param layerIndex Layer to extract from
     * @return Feature tensor
     */
    Tensor extractFeatures(const Tensor& input, int layerIndex);
    
    /**
     * @brief Compute loss (Cross-Entropy)
     * 
     * L = -Σ y_i log(ŷ_i)
     * 
     * Where:
     * - y_i: true label (one-hot)
     * - ŷ_i: predicted probability
     */
    float computeLoss(const Tensor& predictions, int trueLabel);
    
    /**
     * @brief Compute accuracy
     * @param data Input data
     * @param labels True labels
     * @return Accuracy [0, 1]
     */
    float computeAccuracy(const std::vector<Tensor>& data,
                         const std::vector<int>& labels);
    
    /**
     * @brief Save model to file
     * @param filename Output file path
     * @return true if successful
     */
    bool saveModel(const std::string& filename);
    
    /**
     * @brief Load model from file
     * @param filename Input file path
     * @return true if successful
     */
    bool loadModel(const std::string& filename);
    
    /**
     * @brief Set training mode
     * @param training true for training, false for evaluation
     */
    void setTrainingMode(bool training);
    
    /**
     * @brief Get training history
     */
    const std::vector<float>& getTrainLosses() const { return trainLosses_; }
    const std::vector<float>& getValidationLosses() const { return validationLosses_; }
    const std::vector<float>& getTrainAccuracies() const { return trainAccuracies_; }
    const std::vector<float>& getValidationAccuracies() const { return validationAccuracies_; }
    
    /**
     * @brief Get number of layers
     */
    size_t getNumLayers() const { return layers_.size(); }
    
    /**
     * @brief Get total number of parameters
     */
    size_t getTotalParameters() const;
    
    /**
     * @brief Set learning rate
     */
    void setLearningRate(float lr) { learningRate_ = lr; }
    
    /**
     * @brief Get learning rate
     */
    float getLearningRate() const { return learningRate_; }
    
    /**
     * @brief Print network architecture
     */
    void printArchitecture() const;
};

/**
 * @brief Helper functions for data preprocessing
 */
namespace Utils {
    /**
     * @brief Convert OpenCV Mat to Tensor
     * @param image Input image
     * @param normalize Normalize to [0, 1]
     * @return Tensor representation
     */
    Tensor matToTensor(const cv::Mat& image, bool normalize = true);
    
    /**
     * @brief Convert Tensor to OpenCV Mat
     * @param tensor Input tensor
     * @return OpenCV Mat
     */
    cv::Mat tensorToMat(const Tensor& tensor);
    
    /**
     * @brief One-hot encode label
     * @param label Class label
     * @param numClasses Number of classes
     * @return One-hot encoded tensor
     */
    Tensor oneHotEncode(int label, int numClasses);
    
    /**
     * @brief Augment image (rotation, flip, etc.)
     * @param image Input image
     * @return Augmented image
     */
    cv::Mat augmentImage(const cv::Mat& image);
    
    /**
     * @brief Shuffle dataset
     * @param data Dataset
     * @param labels Labels
     */
    void shuffleDataset(std::vector<Tensor>& data, std::vector<int>& labels);
}

} // namespace DL
} // namespace MotionTracking

#endif // CNN_H
