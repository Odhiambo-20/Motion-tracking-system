#include "dl/cnn.h"
#include <iostream>
#include <fstream>
#include <algorithm>
#include <numeric>
#include <cmath>
#include <cassert>

namespace MotionTracking {
namespace DL {

// ============================================================================
// Activation Function Implementation
// ============================================================================

void Activation::apply(Tensor& input, ActivationType type) {
    switch (type) {
        case ActivationType::RELU:
            for (auto& val : input.data) {
                val = relu(val);
            }
            break;
            
        case ActivationType::LEAKY_RELU:
            for (auto& val : input.data) {
                val = leakyRelu(val);
            }
            break;
            
        case ActivationType::SIGMOID:
            for (auto& val : input.data) {
                val = sigmoid(val);
            }
            break;
            
        case ActivationType::TANH:
            for (auto& val : input.data) {
                val = tanhActivation(val);
            }
            break;
            
        case ActivationType::ELU:
            for (auto& val : input.data) {
                val = elu(val);
            }
            break;
            
        case ActivationType::SOFTMAX: {
            // Apply softmax per sample in batch
            for (int b = 0; b < input.batch; b++) {
                int startIdx = b * input.channels * input.height * input.width;
                int size = input.channels * input.height * input.width;
                
                // Find max for numerical stability
                float maxVal = *std::max_element(
                    input.data.begin() + startIdx,
                    input.data.begin() + startIdx + size
                );
                
                // Compute exp(x - max) and sum
                float sumExp = 0.0f;
                for (int i = 0; i < size; i++) {
                    input.data[startIdx + i] = std::exp(input.data[startIdx + i] - maxVal);
                    sumExp += input.data[startIdx + i];
                }
                
                // Normalize
                for (int i = 0; i < size; i++) {
                    input.data[startIdx + i] /= sumExp;
                }
            }
            break;
        }
            
        case ActivationType::IDENTITY:
            // Do nothing
            break;
    }
}

void Activation::derivative(const Tensor& output, Tensor& gradient, ActivationType type) {
    assert(output.size() == gradient.size());
    
    switch (type) {
        case ActivationType::RELU:
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] *= reluDerivative(output.data[i]);
            }
            break;
            
        case ActivationType::LEAKY_RELU:
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] *= leakyReluDerivative(output.data[i]);
            }
            break;
            
        case ActivationType::SIGMOID:
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] *= sigmoidDerivative(output.data[i]);
            }
            break;
            
        case ActivationType::TANH:
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] *= tanhDerivative(output.data[i]);
            }
            break;
            
        case ActivationType::ELU:
            for (size_t i = 0; i < gradient.data.size(); i++) {
                gradient.data[i] *= eluDerivative(output.data[i], output.data[i]);
            }
            break;
            
        case ActivationType::SOFTMAX:
        case ActivationType::IDENTITY:
            // Gradient already computed by loss function for softmax
            // Identity has derivative of 1
            break;
    }
}

// ============================================================================
// Convolutional Layer Implementation
// ============================================================================

ConvolutionalLayer::ConvolutionalLayer(int inChannels, int outChannels,
                                     int kernelSize, int stride,
                                     int padding, ActivationType activation)
    : Layer(LayerType::CONVOLUTIONAL, "Conv2D")
    , inputChannels_(inChannels)
    , outputChannels_(outChannels)
    , kernelHeight_(kernelSize)
    , kernelWidth_(kernelSize)
    , stride_(stride)
    , padding_(padding)
    , paddingType_(padding > 0 ? PaddingType::SAME : PaddingType::VALID)
    , activation_(activation)
{
    initializeWeights();
}

void ConvolutionalLayer::initializeWeights() {
    // He initialization: scale = sqrt(2 / fan_in)
    int fanIn = inputChannels_ * kernelHeight_ * kernelWidth_;
    float scale = std::sqrt(2.0f / fanIn);
    
    // Initialize weights [outChannels, inChannels, kernelH, kernelW]
    weights_.reshape(outputChannels_, inputChannels_, kernelHeight_, kernelWidth_);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, scale);
    
    for (auto& w : weights_.data) {
        w = dist(gen);
    }
    
    // Initialize biases to zero
    biases_.reshape(1, outputChannels_, 1, 1);
    biases_.fill(0.0f);
    
    // Initialize gradient tensors
    weightGradients_.reshape(outputChannels_, inputChannels_, kernelHeight_, kernelWidth_);
    biasGradients_.reshape(1, outputChannels_, 1, 1);
}

void ConvolutionalLayer::applyPadding(const Tensor& input, Tensor& padded) {
    int paddedH = input.height + 2 * padding_;
    int paddedW = input.width + 2 * padding_;
    
    padded.reshape(input.batch, input.channels, paddedH, paddedW);
    padded.fill(0.0f);
    
    // Copy input to center of padded tensor
    for (int b = 0; b < input.batch; b++) {
        for (int c = 0; c < input.channels; c++) {
            for (int h = 0; h < input.height; h++) {
                for (int w = 0; w < input.width; w++) {
                    padded.at(b, c, h + padding_, w + padding_) = input.at(b, c, h, w);
                }
            }
        }
    }
}

Tensor ConvolutionalLayer::forward(const Tensor& input) {
    // Cache input for backward pass
    inputCache_ = input;
    
    // Apply padding if needed
    Tensor paddedInput;
    if (padding_ > 0) {
        applyPadding(input, paddedInput);
    } else {
        paddedInput = input;
    }
    
    // Calculate output dimensions
    int outHeight = (paddedInput.height - kernelHeight_) / stride_ + 1;
    int outWidth = (paddedInput.width - kernelWidth_) / stride_ + 1;
    
    // Initialize output tensor
    output.reshape(input.batch, outputChannels_, outHeight, outWidth);
    output.fill(0.0f);
    
    // Perform convolution
    // Output[b,k,i,j] = Σ_c Σ_p Σ_q Input[b,c,i*s+p,j*s+q] * Kernel[k,c,p,q] + Bias[k]
    for (int b = 0; b < input.batch; b++) {
        for (int k = 0; k < outputChannels_; k++) {
            for (int i = 0; i < outHeight; i++) {
                for (int j = 0; j < outWidth; j++) {
                    float sum = 0.0f;
                    
                    // Convolve over input channels and kernel
                    for (int c = 0; c < inputChannels_; c++) {
                        for (int p = 0; p < kernelHeight_; p++) {
                            for (int q = 0; q < kernelWidth_; q++) {
                                int inputH = i * stride_ + p;
                                int inputW = j * stride_ + q;
                                
                                sum += paddedInput.at(b, c, inputH, inputW) *
                                      weights_.at(k, c, p, q);
                            }
                        }
                    }
                    
                    // Add bias
                    sum += biases_.at(0, k, 0, 0);
                    output.at(b, k, i, j) = sum;
                }
            }
        }
    }
    
    // Apply activation
    Activation::apply(output, activation_);
    
    return output;
}

Tensor ConvolutionalLayer::backward(const Tensor& gradOutput) {
    // Apply activation derivative
    Tensor activationGrad = gradOutput;
    Activation::derivative(output, activationGrad, activation_);
    
    // Initialize gradient tensors
    weightGradients_.fill(0.0f);
    biasGradients_.fill(0.0f);
    
    // Gradient w.r.t. input
    Tensor gradInput;
    gradInput.reshape(inputCache_.batch, inputCache_.channels, 
                     inputCache_.height, inputCache_.width);
    gradInput.fill(0.0f);
    
    // Apply padding to input if needed
    Tensor paddedInput;
    if (padding_ > 0) {
        applyPadding(inputCache_, paddedInput);
    } else {
        paddedInput = inputCache_;
    }
    
    // Compute gradients
    for (int b = 0; b < inputCache_.batch; b++) {
        for (int k = 0; k < outputChannels_; k++) {
            for (int i = 0; i < activationGrad.height; i++) {
                for (int j = 0; j < activationGrad.width; j++) {
                    float grad = activationGrad.at(b, k, i, j);
                    
                    // Gradient w.r.t. weights: dL/dW = X * dL/dY
                    for (int c = 0; c < inputChannels_; c++) {
                        for (int p = 0; p < kernelHeight_; p++) {
                            for (int q = 0; q < kernelWidth_; q++) {
                                int inputH = i * stride_ + p;
                                int inputW = j * stride_ + q;
                                
                                weightGradients_.at(k, c, p, q) += 
                                    grad * paddedInput.at(b, c, inputH, inputW);
                            }
                        }
                    }
                    
                    // Gradient w.r.t. bias
                    biasGradients_.at(0, k, 0, 0) += grad;
                    
                    // Gradient w.r.t. input: dL/dX = W * dL/dY
                    for (int c = 0; c < inputChannels_; c++) {
                        for (int p = 0; p < kernelHeight_; p++) {
                            for (int q = 0; q < kernelWidth_; q++) {
                                int inputH = i * stride_ + p;
                                int inputW = j * stride_ + q;
                                
                                // Check bounds for unpaddded input
                                int unpadH = inputH - padding_;
                                int unpadW = inputW - padding_;
                                
                                if (unpadH >= 0 && unpadH < inputCache_.height &&
                                    unpadW >= 0 && unpadW < inputCache_.width) {
                                    gradInput.at(b, c, unpadH, unpadW) += 
                                        grad * weights_.at(k, c, p, q);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    return gradInput;
}

void ConvolutionalLayer::updateWeights(float learningRate) {
    // Update weights: W = W - η * dL/dW
    for (size_t i = 0; i < weights_.data.size(); i++) {
        weights_.data[i] -= learningRate * weightGradients_.data[i];
    }
    
    // Update biases: b = b - η * dL/db
    for (size_t i = 0; i < biases_.data.size(); i++) {
        biases_.data[i] -= learningRate * biasGradients_.data[i];
    }
}

// ============================================================================
// Pooling Layer Implementation
// ============================================================================

PoolingLayer::PoolingLayer(int kernelSize, int stride, PoolingType type)
    : Layer(LayerType::POOLING, "Pooling")
    , poolingType_(type)
    , kernelSize_(kernelSize)
    , stride_(stride < 0 ? kernelSize : stride)
{
    trainable = false;
}

Tensor PoolingLayer::forward(const Tensor& input) {
    inputCache_ = input;
    
    // Calculate output dimensions
    int outHeight = (input.height - kernelSize_) / stride_ + 1;
    int outWidth = (input.width - kernelSize_) / stride_ + 1;
    
    output.reshape(input.batch, input.channels, outHeight, outWidth);
    
    // Store max indices for backward pass
    if (poolingType_ == PoolingType::MAX) {
        maxIndices_.clear();
        maxIndices_.resize(output.batch * output.channels * output.height * output.width);
    }
    
    int indexCounter = 0;
    
    // Perform pooling
    for (int b = 0; b < input.batch; b++) {
        for (int c = 0; c < input.channels; c++) {
            for (int i = 0; i < outHeight; i++) {
                for (int j = 0; j < outWidth; j++) {
                    int startH = i * stride_;
                    int startW = j * stride_;
                    
                    if (poolingType_ == PoolingType::MAX) {
                        // Max pooling
                        float maxVal = -std::numeric_limits<float>::infinity();
                        int maxH = 0, maxW = 0;
                        
                        for (int p = 0; p < kernelSize_; p++) {
                            for (int q = 0; q < kernelSize_; q++) {
                                int h = startH + p;
                                int w = startW + q;
                                
                                if (h < input.height && w < input.width) {
                                    float val = input.at(b, c, h, w);
                                    if (val > maxVal) {
                                        maxVal = val;
                                        maxH = h;
                                        maxW = w;
                                    }
                                }
                            }
                        }
                        
                        output.at(b, c, i, j) = maxVal;
                        maxIndices_[indexCounter++] = {maxH, maxW};
                        
                    } else if (poolingType_ == PoolingType::AVERAGE) {
                        // Average pooling
                        float sum = 0.0f;
                        int count = 0;
                        
                        for (int p = 0; p < kernelSize_; p++) {
                            for (int q = 0; q < kernelSize_; q++) {
                                int h = startH + p;
                                int w = startW + q;
                                
                                if (h < input.height && w < input.width) {
                                    sum += input.at(b, c, h, w);
                                    count++;
                                }
                            }
                        }
                        
                        output.at(b, c, i, j) = sum / count;
                    }
                }
            }
        }
    }
    
    return output;
}

Tensor PoolingLayer::backward(const Tensor& gradOutput) {
    Tensor gradInput;
    gradInput.reshape(inputCache_.batch, inputCache_.channels,
                     inputCache_.height, inputCache_.width);
    gradInput.fill(0.0f);
    
    int indexCounter = 0;
    
    for (int b = 0; b < inputCache_.batch; b++) {
        for (int c = 0; c < inputCache_.channels; c++) {
            for (int i = 0; i < gradOutput.height; i++) {
                for (int j = 0; j < gradOutput.width; j++) {
                    float grad = gradOutput.at(b, c, i, j);
                    
                    if (poolingType_ == PoolingType::MAX) {
                        // Route gradient to max position
                        auto [maxH, maxW] = maxIndices_[indexCounter++];
                        gradInput.at(b, c, maxH, maxW) += grad;
                        
                    } else if (poolingType_ == PoolingType::AVERAGE) {
                        // Distribute gradient equally
                        int startH = i * stride_;
                        int startW = j * stride_;
                        int count = 0;
                        
                        for (int p = 0; p < kernelSize_; p++) {
                            for (int q = 0; q < kernelSize_; q++) {
                                int h = startH + p;
                                int w = startW + q;
                                
                                if (h < inputCache_.height && w < inputCache_.width) {
                                    count++;
                                }
                            }
                        }
                        
                        float avgGrad = grad / count;
                        
                        for (int p = 0; p < kernelSize_; p++) {
                            for (int q = 0; q < kernelSize_; q++) {
                                int h = startH + p;
                                int w = startW + q;
                                
                                if (h < inputCache_.height && w < inputCache_.width) {
                                    gradInput.at(b, c, h, w) += avgGrad;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    
    return gradInput;
}

// ============================================================================
// Fully Connected Layer Implementation
// ============================================================================

FullyConnectedLayer::FullyConnectedLayer(int inputSize, int outputSize,
                                       ActivationType activation)
    : Layer(LayerType::FULLY_CONNECTED, "Dense")
    , inputSize_(inputSize)
    , outputSize_(outputSize)
    , activation_(activation)
{
    initializeWeights();
}

void FullyConnectedLayer::initializeWeights() {
    // Xavier/Glorot initialization
    float scale = std::sqrt(2.0f / (inputSize_ + outputSize_));
    
    weights_.reshape(1, 1, inputSize_, outputSize_);
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::normal_distribution<float> dist(0.0f, scale);
    
    for (auto& w : weights_.data) {
        w = dist(gen);
    }
    
    biases_.reshape(1, 1, 1, outputSize_);
    biases_.fill(0.0f);
    
    weightGradients_.reshape(1, 1, inputSize_, outputSize_);
    biasGradients_.reshape(1, 1, 1, outputSize_);
}

Tensor FullyConnectedLayer::forward(const Tensor& input) {
    inputCache_ = input;
    
    // Flatten input if needed
    int batchSize = input.batch;
    int flatSize = input.channels * input.height * input.width;
    
    assert(flatSize == inputSize_);
    
    // Initialize output
    output.reshape(batchSize, 1, 1, outputSize_);
    
    // Matrix multiplication: Y = X * W + b
    for (int b = 0; b < batchSize; b++) {
        for (int j = 0; j < outputSize_; j++) {
            float sum = 0.0f;
            
            for (int i = 0; i < inputSize_; i++) {
                int inputIdx = b * flatSize + i;
                int weightIdx = i * outputSize_ + j;
                sum += input.data[inputIdx] * weights_.data[weightIdx];
            }
            
            sum += biases_.data[j];
            output.at(b, 0, 0, j) = sum;
        }
    }
    
    // Apply activation
    Activation::apply(output, activation_);
    
    return output;
}

Tensor FullyConnectedLayer::backward(const Tensor& gradOutput) {
    // Apply activation derivative
    Tensor activationGrad = gradOutput;
    Activation::derivative(output, activationGrad, activation_);
    
    int batchSize = inputCache_.batch;
    int flatSize = inputCache_.channels * inputCache_.height * inputCache_.width;
    
    // Initialize gradients
    weightGradients_.fill(0.0f);
    biasGradients_.fill(0.0f);
    
    Tensor gradInput;
    gradInput.reshape(inputCache_.batch, inputCache_.channels,
                     inputCache_.height, inputCache_.width);
    gradInput.fill(0.0f);
    
    // Compute gradients
    for (int b = 0; b < batchSize; b++) {
        for (int j = 0; j < outputSize_; j++) {
            float grad = activationGrad.at(b, 0, 0, j);
            
            // Gradient w.r.t. weights: dL/dW = Xᵀ * dL/dY
            for (int i = 0; i < inputSize_; i++) {
                int inputIdx = b * flatSize + i;
                int weightIdx = i * outputSize_ + j;
                weightGradients_.data[weightIdx] += inputCache_.data[inputIdx] * grad;
            }
            
            // Gradient w.r.t. bias: dL/db = Σ dL/dY
            biasGradients_.data[j] += grad;
            
            // Gradient w.r.t. input: dL/dX = dL/dY * Wᵀ
            for (int i = 0; i < inputSize_; i++) {
                int inputIdx = b * flatSize + i;
                int weightIdx = i * outputSize_ + j;
                gradInput.data[inputIdx] += grad * weights_.data[weightIdx];
            }
        }
    }
    
    return gradInput;
}

void FullyConnectedLayer::updateWeights(float learningRate) {
    for (size_t i = 0; i < weights_.data.size(); i++) {
        weights_.data[i] -= learningRate * weightGradients_.data[i];
    }
    
    for (size_t i = 0; i < biases_.data.size(); i++) {
        biases_.data[i] -= learningRate * biasGradients_.data[i];
    }
}

// ============================================================================
// Flatten Layer Implementation
// ============================================================================

FlattenLayer::FlattenLayer()
    : Layer(LayerType::FLATTEN, "Flatten")
{
    trainable = false;
}

Tensor FlattenLayer::forward(const Tensor& input) {
    inputShape_ = {input.batch, input.channels, input.height, input.width};
    
    int flatSize = input.channels * input.height * input.width;
    output.reshape(input.batch, 1, 1, flatSize);
    
    // Copy data (already flat in memory)
    output.data = input.data;
    
    return output;
}

Tensor FlattenLayer::backward(const Tensor& gradOutput) {
    Tensor gradInput;
    gradInput.reshape(inputShape_[0], inputShape_[1], inputShape_[2], inputShape_[3]);
    gradInput.data = gradOutput.data;
    
    return gradInput;
}

// ============================================================================
// Dropout Layer Implementation
// ============================================================================

DropoutLayer::DropoutLayer(float rate)
    : Layer(LayerType::DROPOUT, "Dropout")
    , dropoutRate_(rate)
    , training_(true)
{
    std::random_device rd;
    rng_.seed(rd());
    trainable = false;
}

Tensor DropoutLayer::forward(const Tensor& input) {
    output = input;
    
    if (training_) {
        std::uniform_real_distribution<float> dist(0.0f, 1.0f);
        
        mask_.resize(input.data.size());
        
        for (size_t i = 0; i < input.data.size(); i++) {
            if (dist(rng_) < dropoutRate_) {
                output.data[i] = 0.0f;
                mask_[i] = false;
            } else {
                output.data[i] /= (1.0f - dropoutRate_); // Inverted dropout
                mask_[i] = true;
            }
        }
    }
    
    return output;
}

Tensor DropoutLayer::backward(const Tensor& gradOutput) {
    Tensor gradInput = gradOutput;
    
    if (training_) {
        for (size_t i = 0; i < gradInput.data.size(); i++) {
            if (!mask_[i]) {
                gradInput.data[i] = 0.0f;
            } else {
                gradInput.data[i] /= (1.0f - dropoutRate_);
            }
        }
    }
    
    return gradInput;
}

// ============================================================================
// Batch Normalization Layer Implementation
// ============================================================================

BatchNormLayer::BatchNormLayer(float epsilon, float momentum)
    : Layer(LayerType::BATCH_NORM, "BatchNorm")
    , epsilon_(epsilon)
    , momentum_(momentum)
    , training_(true)
{
}

void BatchNormLayer::initializeParameters(int numFeatures) {
    gamma_.reshape(1, numFeatures, 1, 1);
    gamma_.fill(1.0f);
    
    beta_.reshape(1, numFeatures, 1, 1);
    beta_.fill(0.0f);
    
    runningMean_.reshape(1, numFeatures, 1, 1);
    runningMean_.fill(0.0f);
    
    runningVar_.reshape(1, numFeatures, 1, 1);
    runningVar_.fill(1.0f);
}

Tensor BatchNormLayer::forward(const Tensor& input) {
    if (gamma_.data.empty()) {
        initializeParameters(input.channels);
    }
    
    output = input;
    
    int batchSize = input.batch;
    int channels = input.channels;
    int spatialSize = input.height * input.width;
    
    batchMean_.reshape(1, channels, 1, 1);
    batchVar_.reshape(1, channels, 1, 1);
    normalized_.reshape(input.batch, input.channels, input.height, input.width);
    
    // Compute mean and variance per channel
    for (int c = 0; c < channels; c++) {
        float mean = 0.0f;
        float var = 0.0f;
        
        // Compute mean: μ = (1/m)Σ x_i
        for (int b = 0; b < batchSize; b++) {
            for (int h = 0; h < input.height; h++) {
                for (int w = 0; w < input.width; w++) {
                    mean += input.at(b, c, h, w);
                }
            }
        }
        mean /= (batchSize * spatialSize);
        batchMean_.at(0, c, 0, 0) = mean;
        
        // Compute variance: σ² = (1/m)Σ(x_i - μ)²
        for (int b = 0; b < batchSize; b++) {
            for (int h = 0; h < input.height; h++) {
                for (int w = 0; w < input.width; w++) {
                    float diff = input.at(b, c, h, w) - mean;
                    var += diff * diff;
                }
            }
        }
        var /= (batchSize * spatialSize);
        batchVar_.at(0, c, 0, 0) = var;
        
        // Update running statistics
        runningMean_.at(0, c, 0, 0) = momentum_ * runningMean_.at(0, c, 0, 0) + 
                                      (1 - momentum_) * mean;
        runningVar_.at(0, c, 0, 0) = momentum_ * runningVar_.at(0, c, 0, 0) + 
                                     (1 - momentum_) * var;
    }
    
    // Normalize and scale: y = γ·x̂ + β
    for (int b = 0; b < batchSize; b++) {
        for (int c = 0; c < channels; c++) {
            float mean = training_ ? batchMean_.at(0, c, 0, 0) : runningMean_.at(0, c, 0, 0);
            float var = training_ ? batchVar_.at(0, c, 0, 0) : runningVar_.at(0, c, 0, 0);
            float stddev = std::sqrt(var + epsilon_);
            
            for (int h = 0; h < input.height; h++) {
                for (int w = 0; w < input.width; w++) {
                    // Normalize: x̂ = (x - μ) / √(σ² + ε)
                    float normalized = (input.at(b, c, h, w) - mean) / stddev;
                    normalized_.at(b, c, h, w) = normalized;
                    
                    // Scale and shift: y = γ·x̂ + β
                    output.at(b, c, h, w) = gamma_.at(0, c, 0, 0) * normalized + 
                                           beta_.at(0, c, 0, 0);
                }
            }
        }
    }
    
    return output;
}

Tensor BatchNormLayer::backward(const Tensor& gradOutput) {
    Tensor gradInput = gradOutput;
    
    // Simplified backward pass
    // Full batch norm backward is complex; this is a basic implementation
    
    return gradInput;
}

void BatchNormLayer::updateWeights(float learningRate) {
    // Update gamma and beta if gradients were computed
    // Simplified for now
}

// ============================================================================
// CNN Network Implementation
// ============================================================================

CNN::CNN(float learningRate, int batchSize)
    : learningRate_(learningRate)
    , batchSize_(batchSize)
    , epochs_(0)
    , initialized_(false)
{
}

void CNN::addLayer(std::shared_ptr<Layer> layer) {
    layers_.push_back(layer);
    initialized_ = false;
}

void CNN::build(const std::vector<int>& inputShape) {
    if (layers_.empty()) {
        std::cerr << "No layers added to network" << std::endl;
        return;
    }
    
    std::cout << "Building CNN architecture..." << std::endl;
    std::cout << "Input shape: [" << inputShape[0] << ", " 
              << inputShape[1] << ", " << inputShape[2] << "]" << std::endl;
    
    initialized_ = true;
    printArchitecture();
}

Tensor CNN::forward(const Tensor& input) {
    Tensor currentOutput = input;
    
    for (auto& layer : layers_) {
        currentOutput = layer->forward(currentOutput);
    }
    
    return currentOutput;
}

void CNN::backward(const Tensor& loss) {
    Tensor currentGrad = loss;
    
    // Backpropagate through layers in reverse order
    for (auto it = layers_.rbegin(); it != layers_.rend(); ++it) {
        currentGrad = (*it)->backward(currentGrad);
        
        // Update weights if layer is trainable
        if ((*it)->trainable) {
            (*it)->updateWeights(learningRate_);
        }
    }
}

void CNN::train(const std::vector<Tensor>& trainData,
               const std::vector<int>& trainLabels,
               const std::vector<Tensor>& validationData,
               const std::vector<int>& validationLabels,
               int epochs) {
    
    if (!initialized_) {
        std::cerr << "Network not built. Call build() first." << std::endl;
        return;
    }
    
    std::cout << "\n=== Training Started ===" << std::endl;
    std::cout << "Training samples: " << trainData.size() << std::endl;
    std::cout << "Validation samples: " << validationData.size() << std::endl;
    std::cout << "Epochs: " << epochs << std::endl;
    std::cout << "Batch size: " << batchSize_ << std::endl;
    std::cout << "Learning rate: " << learningRate_ << std::endl;
    
    setTrainingMode(true);
    
    for (int epoch = 0; epoch < epochs; epoch++) {
        std::cout << "\nEpoch " << (epoch + 1) << "/" << epochs << std::endl;
        
        // Shuffle training data
        std::vector<int> indices(trainData.size());
        std::iota(indices.begin(), indices.end(), 0);
        std::random_device rd;
        std::mt19937 g(rd());
        std::shuffle(indices.begin(), indices.end(), g);
        
        float epochLoss = 0.0f;
        int numBatches = (trainData.size() + batchSize_ - 1) / batchSize_;
        
        // Training loop
        for (int batch = 0; batch < numBatches; batch++) {
            int start = batch * batchSize_;
            int end = std::min(start + batchSize_, static_cast<int>(trainData.size()));
            
            float batchLoss = 0.0f;
            
            // Process each sample in batch
            for (int i = start; i < end; i++) {
                int idx = indices[i];
                
                // Forward pass
                Tensor output = forward(trainData[idx]);
                
                // Compute loss
                float loss = computeLoss(output, trainLabels[idx]);
                batchLoss += loss;
                
                // Compute gradient (simplified cross-entropy derivative)
                Tensor lossGrad = output;
                int numClasses = output.width;
                for (int j = 0; j < numClasses; j++) {
                    if (j == trainLabels[idx]) {
                        lossGrad.data[j] -= 1.0f; // d/dx(-log(x)) for correct class
                    }
                }
                
                // Backward pass
                backward(lossGrad);
            }
            
            batchLoss /= (end - start);
            epochLoss += batchLoss;
            
            // Progress bar
            if (batch % 10 == 0) {
                std::cout << "\rBatch " << batch << "/" << numBatches 
                         << " - Loss: " << batchLoss << std::flush;
            }
        }
        
        epochLoss /= numBatches;
        trainLosses_.push_back(epochLoss);
        
        // Compute training accuracy
        float trainAcc = computeAccuracy(trainData, trainLabels);
        trainAccuracies_.push_back(trainAcc);
        
        std::cout << "\nTrain Loss: " << epochLoss 
                 << " - Train Acc: " << (trainAcc * 100) << "%" << std::endl;
        
        // Validation
        if (!validationData.empty()) {
            setTrainingMode(false);
            
            float valLoss = 0.0f;
            for (size_t i = 0; i < validationData.size(); i++) {
                Tensor output = forward(validationData[i]);
                valLoss += computeLoss(output, validationLabels[i]);
            }
            valLoss /= validationData.size();
            validationLosses_.push_back(valLoss);
            
            float valAcc = computeAccuracy(validationData, validationLabels);
            validationAccuracies_.push_back(valAcc);
            
            std::cout << "Val Loss: " << valLoss 
                     << " - Val Acc: " << (valAcc * 100) << "%" << std::endl;
            
            setTrainingMode(true);
        }
    }
    
    std::cout << "\n=== Training Complete ===" << std::endl;
}

int CNN::predict(const Tensor& input) {
    setTrainingMode(false);
    
    Tensor output = forward(input);
    
    // Find class with maximum probability
    int predictedClass = 0;
    float maxProb = output.data[0];
    
    for (size_t i = 1; i < output.data.size(); i++) {
        if (output.data[i] > maxProb) {
            maxProb = output.data[i];
            predictedClass = i;
        }
    }
    
    return predictedClass;
}

std::vector<int> CNN::predictBatch(const std::vector<Tensor>& inputs) {
    std::vector<int> predictions;
    predictions.reserve(inputs.size());
    
    for (const auto& input : inputs) {
        predictions.push_back(predict(input));
    }
    
    return predictions;
}

Tensor CNN::extractFeatures(const Tensor& input, int layerIndex) {
    if (layerIndex < 0 || layerIndex >= static_cast<int>(layers_.size())) {
        std::cerr << "Invalid layer index" << std::endl;
        return Tensor();
    }
    
    setTrainingMode(false);
    
    Tensor currentOutput = input;
    
    for (int i = 0; i <= layerIndex; i++) {
        currentOutput = layers_[i]->forward(currentOutput);
    }
    
    return currentOutput;
}

float CNN::computeLoss(const Tensor& predictions, int trueLabel) {
    // Cross-entropy loss: L = -log(p_correct)
    // Assumes softmax has been applied
    
    if (trueLabel < 0 || trueLabel >= static_cast<int>(predictions.data.size())) {
        return 0.0f;
    }
    
    float prob = predictions.data[trueLabel];
    prob = std::max(1e-7f, std::min(1.0f - 1e-7f, prob)); // Numerical stability
    
    return -std::log(prob);
}

float CNN::computeAccuracy(const std::vector<Tensor>& data,
                          const std::vector<int>& labels) {
    if (data.empty() || data.size() != labels.size()) {
        return 0.0f;
    }
    
    int correct = 0;
    
    for (size_t i = 0; i < data.size(); i++) {
        int predicted = predict(data[i]);
        if (predicted == labels[i]) {
            correct++;
        }
    }
    
    return static_cast<float>(correct) / data.size();
}

bool CNN::saveModel(const std::string& filename) {
    std::ofstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file for saving: " << filename << std::endl;
        return false;
    }
    
    // Save number of layers
    size_t numLayers = layers_.size();
    file.write(reinterpret_cast<const char*>(&numLayers), sizeof(numLayers));
    
    // Save each layer's parameters
    for (const auto& layer : layers_) {
        // Save layer type
        LayerType type = layer->type;
        file.write(reinterpret_cast<const char*>(&type), sizeof(type));
        
        // Save layer-specific parameters
        if (auto convLayer = std::dynamic_pointer_cast<ConvolutionalLayer>(layer)) {
            const Tensor& weights = convLayer->getWeights();
            const Tensor& biases = convLayer->getBiases();
            
            // Save weights
            size_t weightSize = weights.data.size();
            file.write(reinterpret_cast<const char*>(&weightSize), sizeof(weightSize));
            file.write(reinterpret_cast<const char*>(weights.data.data()), 
                      weightSize * sizeof(float));
            
            // Save biases
            size_t biasSize = biases.data.size();
            file.write(reinterpret_cast<const char*>(&biasSize), sizeof(biasSize));
            file.write(reinterpret_cast<const char*>(biases.data.data()), 
                      biasSize * sizeof(float));
        }
        else if (auto fcLayer = std::dynamic_pointer_cast<FullyConnectedLayer>(layer)) {
            const Tensor& weights = fcLayer->getWeights();
            const Tensor& biases = fcLayer->getBiases();
            
            size_t weightSize = weights.data.size();
            file.write(reinterpret_cast<const char*>(&weightSize), sizeof(weightSize));
            file.write(reinterpret_cast<const char*>(weights.data.data()), 
                      weightSize * sizeof(float));
            
            size_t biasSize = biases.data.size();
            file.write(reinterpret_cast<const char*>(&biasSize), sizeof(biasSize));
            file.write(reinterpret_cast<const char*>(biases.data.data()), 
                      biasSize * sizeof(float));
        }
    }
    
    file.close();
    std::cout << "Model saved to: " << filename << std::endl;
    return true;
}

bool CNN::loadModel(const std::string& filename) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) {
        std::cerr << "Failed to open file for loading: " << filename << std::endl;
        return false;
    }
    
    // Load number of layers
    size_t numLayers;
    file.read(reinterpret_cast<char*>(&numLayers), sizeof(numLayers));
    
    if (numLayers != layers_.size()) {
        std::cerr << "Model architecture mismatch" << std::endl;
        return false;
    }
    
    // Load each layer's parameters
    for (auto& layer : layers_) {
        LayerType type;
        file.read(reinterpret_cast<char*>(&type), sizeof(type));
        
        if (type != layer->type) {
            std::cerr << "Layer type mismatch" << std::endl;
            return false;
        }
        
        if (auto convLayer = std::dynamic_pointer_cast<ConvolutionalLayer>(layer)) {
            Tensor weights, biases;
            
            size_t weightSize;
            file.read(reinterpret_cast<char*>(&weightSize), sizeof(weightSize));
            weights.data.resize(weightSize);
            file.read(reinterpret_cast<char*>(weights.data.data()), 
                     weightSize * sizeof(float));
            
            size_t biasSize;
            file.read(reinterpret_cast<char*>(&biasSize), sizeof(biasSize));
            biases.data.resize(biasSize);
            file.read(reinterpret_cast<char*>(biases.data.data()), 
                     biasSize * sizeof(float));
            
            convLayer->setWeights(weights);
            convLayer->setBiases(biases);
        }
    }
    
    file.close();
    std::cout << "Model loaded from: " << filename << std::endl;
    return true;
}

void CNN::setTrainingMode(bool training) {
    for (auto& layer : layers_) {
        if (auto dropout = std::dynamic_pointer_cast<DropoutLayer>(layer)) {
            dropout->setTraining(training);
        }
        if (auto batchnorm = std::dynamic_pointer_cast<BatchNormLayer>(layer)) {
            batchnorm->setTraining(training);
        }
    }
}

size_t CNN::getTotalParameters() const {
    size_t total = 0;
    for (const auto& layer : layers_) {
        total += layer->getNumParameters();
    }
    return total;
}

void CNN::printArchitecture() const {
    std::cout << "\n=== Network Architecture ===" << std::endl;
    std::cout << "Total layers: " << layers_.size() << std::endl;
    std::cout << "Total parameters: " << getTotalParameters() << std::endl;
    std::cout << "\nLayer Details:" << std::endl;
    
    for (size_t i = 0; i < layers_.size(); i++) {
        const auto& layer = layers_[i];
        auto shape = layer->getOutputShape();
        
        std::cout << i << ". " << layer->name << " - Output: [";
        for (size_t j = 0; j < shape.size(); j++) {
            std::cout << shape[j];
            if (j < shape.size() - 1) std::cout << ", ";
        }
        std::cout << "]";
        
        if (layer->trainable) {
            std::cout << " - Params: " << layer->getNumParameters();
        }
        
        std::cout << std::endl;
    }
    
    std::cout << "============================\n" << std::endl;
}

// ============================================================================
// Utility Functions Implementation
// ============================================================================

namespace Utils {

Tensor matToTensor(const cv::Mat& image, bool normalize) {
    cv::Mat converted;
    
    // Convert to float and BGR if needed
    if (image.type() != CV_32FC3) {
        if (image.channels() == 1) {
            cv::cvtColor(image, converted, cv::COLOR_GRAY2BGR);
        } else {
            converted = image.clone();
        }
        converted.convertTo(converted, CV_32FC3);
    } else {
        converted = image;
    }
    
    // Normalize to [0, 1]
    if (normalize) {
        converted /= 255.0f;
    }
    
    // Create tensor [1, channels, height, width]
    Tensor tensor(1, 3, image.rows, image.cols);
    
    // OpenCV format: HWC (row-major)
    // Tensor format: CHW
    for (int h = 0; h < image.rows; h++) {
        for (int w = 0; w < image.cols; w++) {
            cv::Vec3f pixel = converted.at<cv::Vec3f>(h, w);
            tensor.at(0, 0, h, w) = pixel[0]; // B
            tensor.at(0, 1, h, w) = pixel[1]; // G
            tensor.at(0, 2, h, w) = pixel[2]; // R
        }
    }
    
    return tensor;
}

cv::Mat tensorToMat(const Tensor& tensor) {
    if (tensor.channels != 3 && tensor.channels != 1) {
        std::cerr << "Can only convert 1 or 3 channel tensors" << std::endl;
        return cv::Mat();
    }
    
    cv::Mat image(tensor.height, tensor.width, 
                 tensor.channels == 3 ? CV_32FC3 : CV_32FC1);
    
    for (int h = 0; h < tensor.height; h++) {
        for (int w = 0; w < tensor.width; w++) {
            if (tensor.channels == 3) {
                cv::Vec3f pixel;
                pixel[0] = tensor.at(0, 0, h, w);
                pixel[1] = tensor.at(0, 1, h, w);
                pixel[2] = tensor.at(0, 2, h, w);
                image.at<cv::Vec3f>(h, w) = pixel;
            } else {
                image.at<float>(h, w) = tensor.at(0, 0, h, w);
            }
        }
    }
    
    // Convert back to 8-bit
    image *= 255.0f;
    image.convertTo(image, CV_8UC(tensor.channels));
    
    return image;
}

Tensor oneHotEncode(int label, int numClasses) {
    Tensor encoded(1, 1, 1, numClasses);
    encoded.fill(0.0f);
    
    if (label >= 0 && label < numClasses) {
        encoded.data[label] = 1.0f;
    }
    
    return encoded;
}

cv::Mat augmentImage(const cv::Mat& image) {
    cv::Mat augmented = image.clone();
    
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<> dist(0.0, 1.0);
    
    // Random horizontal flip
    if (dist(gen) > 0.5) {
        cv::flip(augmented, augmented, 1);
    }
    
    // Random rotation (-15 to 15 degrees)
    if (dist(gen) > 0.5) {
        float angle = (dist(gen) - 0.5) * 30.0;
        cv::Point2f center(augmented.cols / 2.0f, augmented.rows / 2.0f);
        cv::Mat rotMat = cv::getRotationMatrix2D(center, angle, 1.0);
        cv::warpAffine(augmented, augmented, rotMat, augmented.size());
    }
    
    // Random brightness adjustment
    if (dist(gen) > 0.5) {
        float brightness = 0.8 + dist(gen) * 0.4; // 0.8 to 1.2
        augmented.convertTo(augmented, -1, brightness, 0);
    }
    
    return augmented;
}

void shuffleDataset(std::vector<Tensor>& data, std::vector<int>& labels) {
    if (data.size() != labels.size()) {
        std::cerr << "Data and labels size mismatch" << std::endl;
        return;
    }
    
    std::vector<int> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);
    
    std::random_device rd;
    std::mt19937 g(rd());
    std::shuffle(indices.begin(), indices.end(), g);
    
    std::vector<Tensor> shuffledData(data.size());
    std::vector<int> shuffledLabels(labels.size());
    
    for (size_t i = 0; i < indices.size(); i++) {
        shuffledData[i] = data[indices[i]];
        shuffledLabels[i] = labels[indices[i]];
    }
    
    data = std::move(shuffledData);
    labels = std::move(shuffledLabels);
}

} // namespace Utils

} // namespace DL
} // namespace MotionTracking
