#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <cuda_runtime.h>

using namespace std;

#define CHECK(call) \
{ \
    const cudaError_t error = call; \
    if (error != cudaSuccess) { \
        fprintf(stderr, "Error: %s:%d, ", __FILE__, __LINE__); \
        fprintf(stderr, "code: %d, reason: %s\n", error, \
                cudaGetErrorString(error)); \
        exit(1); \
    } \
}

// ==================== DATA STRUCTURES ====================
struct Image {
    vector<float> data;
    int label;
};

struct ConvLayer {
    int in_channels, out_channels, kernel_size, stride, padding;
    vector<float> weights;
    vector<float> bias;
    vector<float> weight_grad;
    vector<float> bias_grad;
};

struct PoolLayer {
    int pool_size, stride;
};

struct UpsampleLayer {
    int scale_factor;
};

// ==================== CIFAR-10 DATA LOADER ====================
class CIFAR10Dataset {
private:
    vector<Image> train_images;
    vector<Image> test_images;
public:
    bool loadBatch(const string& filename, vector<Image>& images) {
        ifstream file(filename, ios::binary);
        if (!file) {
            cerr << "Cannot open file: " << filename << endl;
            return false;
        }

        const int IMAGE_SIZE = 32 * 32 * 3; 
        while (true) {
            Image img;
            unsigned char label;
            unsigned char buffer[IMAGE_SIZE];

            if (!file.read(reinterpret_cast<char*>(&label), 1)) break;
            if (!file.read(reinterpret_cast<char*>(buffer), IMAGE_SIZE)) break;

            img.label = static_cast<int>(label);
            img.data.resize(IMAGE_SIZE);

            for (int i = 0; i < IMAGE_SIZE; ++i) {
                img.data[i] = static_cast<float>(buffer[i]) / 255.0f;
            }

            images.push_back(move(img));
        }

        file.close();
        return true;
    }

    bool loadDataset(const string& data_path) {
        cout << "Loading CIFAR-10 dataset from: " << data_path << endl;

        for (int i = 1; i <= 5; i++) {
            string filename = data_path + "/data_batch_" + to_string(i) + ".bin";
            if (!loadBatch(filename, train_images)) {
                return false;
            }
        }

        string test_filename = data_path + "/test_batch.bin";
        if (!loadBatch(test_filename, test_images)) {
            return false;
        }

        cout << "Loaded " << train_images.size() << " training images" << endl;
        cout << "Loaded " << test_images.size() << " test images" << endl;

        return true;
    }

    const vector<Image>& getTrainImages() const { return train_images; }
    const vector<Image>& getTestImages() const { return test_images; }
};

// ==================== GPU KERNELS ====================
__global__ void conv2dKernel(const float* input, int H, int W, int in_ch,
                             const float* weights, const float* bias,
                             int out_ch, int k, int s, int p,
                             float* output, int out_H, int out_W) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x; // output width
    int out_y = blockIdx.y * blockDim.y + threadIdx.y; // output height
    int oc = blockIdx.z; // output channel

    if (out_x < out_W && out_y < out_H && oc < out_ch) {
        float sum = bias[oc];

        for (int ic = 0; ic < in_ch; ic++) { // input channel
            for (int kh = 0; kh < k; kh++) { // kernel height
                for (int kw = 0; kw < k; kw++) { // kernel width
                    int in_y = out_y * s + kh - p; // input height
                    int in_x = out_x * s + kw - p; // input width

                    if (in_y >= 0 && in_y < H && in_x >= 0 && in_x < W) {
                        int input_idx = (in_y * W + in_x) * in_ch + ic; // input index
                        int weight_idx = oc*(in_ch*k*k) + ic*(k*k) + kh*(k) + kw // weight index
                        sum += input[input_idx] * weights[weight_idx];
                    }
                }
            }
        }

        int output_idx = (out_y * out_W + out_x) * out_ch + oc;
        output[output_idx] = sum;
    }
}

__global__ void reluKernel(float* data, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        if (data[idx] < 0.0f) data[idx] = 0.0f;
    }
}

__global__ void maxpool2dKernel(const float* input, int H, int W, int channels,
                                int pool_size, int stride,
                                float* output, int* argmax_mask,
                                int out_H, int out_W) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x; // output width
    int out_y = blockIdx.y * blockDim.y + threadIdx.y; // output height
    int c = blockIdx.z; // channel

    if (out_x < out_W && out_y < out_H && c < channels) {
        float max_val = -1e9f;
        int best_idx = -1;

        for (int ph = 0; ph < pool_size; ph++) { // pool height
            for (int pw = 0; pw < pool_size; pw++) { // pool width
                int in_y = out_y * stride + ph;
                int in_x = out_x * stride + pw;

                if (in_y < H && in_x < W) {
                    int input_idx = (in_y * W + in_x) * channels + c;
                    float v = input[input_idx];
                    if (v > max_val) {
                        max_val = v;
                        best_idx = input_idx;
                    }
                }
            }
        }

        int output_idx = (out_y * out_W + out_x) * channels + c;
        output[output_idx] = max_val;
        argmax_mask[output_idx] = best_idx;
    }
}

__global__ void upsample2dKernel(const float* input, int H, int W, int channels,
                                 int scale, float* output, int out_H, int out_W) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x; // output width
    int out_y = blockIdx.y * blockDim.y + threadIdx.y; // output height
    int c = blockIdx.z; // channel

    if (out_x < out_W && out_y < out_H && c < channels) {
        int in_y = out_y / scale;
        int in_x = out_x / scale;

        int input_idx = (in_y * W + in_x) * channels + c; // input index
        int output_idx = (out_y * out_W + out_x) * channels + c; // output index

        output[output_idx] = input[input_idx];
    }
}

__global__ void conv2dBackwardWeightsKernel(
    const float* input, int H, int W, int in_ch,
    const float* grad_output, int out_H, int out_W, int out_ch,
    float* grad_weights, int k, int s, int p) {
    int oc = blockIdx.z; // output channel
    int ic = blockIdx.y;  // input channel
    int kh = (blockIdx.x * blockDim.x + threadIdx.x) / k;  // kernel height
    int kw = (blockIdx.x * blockDim.x + threadIdx.x) % k; // kernel width
    
    if (oc >= out_ch || ic >= in_ch || kh >= k || kw >= k) return;
    
    float grad_w = 0.0f;

    for (int oh = 0; oh < out_H; oh++) { // output height
        for (int ow = 0; ow < out_W; ow++) { // output width
            int ih = oh * s + kh - p; // input height
            int iw = ow * s + kw - p; // input width

            if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                int input_idx = (ih * W + iw) * in_ch + ic; // input index
                int output_idx = (oh * out_W + ow) * out_ch + oc; // output index
                grad_w += input[input_idx] * grad_output[output_idx];
            }
        }
    }

    int weight_idx = ((oc * in_ch + ic) * k + kh) * k + kw;
    atomicAdd(&grad_weights[weight_idx], grad_w);
}

__global__ void conv2dBackwardBiasKernel(
    const float* grad_output, int out_H, int out_W, int out_ch,
    float* grad_bias) {
    int oc = blockIdx.x * blockDim.x + threadIdx.x; // output channel
    
    if (oc >= out_ch) return;
    
    float grad_b = 0.0f;
    
    for (int oh = 0; oh < out_H; oh++) { // output height
        for (int ow = 0; ow < out_W; ow++) { // output width
            int output_idx = (oh * out_W + ow) * out_ch + oc; // output index
            grad_b += grad_output[output_idx];
        }
    }
    
    atomicAdd(&grad_bias[oc], grad_b);
}

__global__ void conv2dBackwardInputKernel(
    const float* grad_output, int out_H, int out_W, int out_ch,
    const float* weights, int in_ch, int k, int s, int p,
    float* grad_input, int H, int W) {
    int iw = blockIdx.x * blockDim.x + threadIdx.x; // input width
    int ih = blockIdx.y * blockDim.y + threadIdx.y; // input height
    int ic = blockIdx.z;
    
    if (iw >= W || ih >= H || ic >= in_ch) return;
    
    float grad_sum = 0.0f;
    
    for (int oc = 0; oc < out_ch; oc++) { // output channel
        for (int kh = 0; kh < k; kh++) { // kernel height
            for (int kw = 0; kw < k; kw++) { // kernel width
                int oh = (ih + p - kh) / s; // output height
                int ow = (iw + p - kw) / s; // output width
                
                if (oh >= 0 && oh < out_H && ow >= 0 && ow < out_W) { 
                    if ((ih + p - kh) % s == 0 && (iw + p - kw) % s == 0) {
                        int output_idx = (oh * out_W + ow) * out_ch + oc;
                        int weight_idx = ((oc * in_ch + ic) * k + kh) * k + kw;
                        grad_sum += grad_output[output_idx] * weights[weight_idx];
                    }
                }
            }
        }
    }
    
    int input_idx = (ih * W + iw) * in_ch + ic;
    grad_input[input_idx] = grad_sum;
}

__global__ void reluBackwardKernel(const float* input, const float* grad_output,
                                   float* grad_input, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad_input[idx] = (input[idx] > 0.0f) ? grad_output[idx] : 0.0f;
    }
}

__global__ void maxpool2dBackwardKernel(
    const int* argmax_mask, int H, int W, int channels,
    const float* grad_output, float* grad_input,
    int out_H, int out_W, int base) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x; // output width
    int out_y = blockIdx.y * blockDim.y + threadIdx.y; // output height
    int c_local = blockIdx.z; // local channel
    int c = base + c_local; // global channel

    if (out_x >= out_W || out_y >= out_H || c >= channels) return;

    int output_idx = (out_y * out_W + out_x) * channels + c;
    int input_idx = argmax_mask[output_idx];

    if (input_idx >= 0) {
        atomicAdd(&grad_input[input_idx], grad_output[output_idx]);
    }
}

__global__ void upsample2dBackwardKernel(
    const float* grad_output, int out_H, int out_W, int channels,
    int scale, float* grad_input, int in_H, int in_W, int base) {
    int out_x = blockIdx.x * blockDim.x + threadIdx.x; // output width
    int out_y = blockIdx.y * blockDim.y + threadIdx.y; // output height
    int c_local = blockIdx.z; // local channel
    int c = base + c_local; // global channel

    if (out_x >= out_W || out_y >= out_H || c >= channels) return;

    int in_y = out_y / scale; // input height
    int in_x = out_x / scale; // input width

    int output_idx = (out_y * out_W + out_x) * channels + c;
    int input_idx = (in_y * in_W + in_x) * channels + c;

    atomicAdd(&grad_input[input_idx], grad_output[output_idx]);
}

__global__ void mseLossBackwardKernel(
    const float* pred, const float* target,
    float* grad, int size) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        grad[idx] = (2.0f / size) * (pred[idx] - target[idx]);
    }
}

__global__ void mseLossKernel(
    const float* pred, const float* target,
    float* partial_sums, int size) {
    extern __shared__ float sdata[];
    
    int tid = threadIdx.x; 
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    
    float sum = 0.0f;
    if (idx < size) {
        float diff = pred[idx] - target[idx];
        sum = diff * diff;
    }
    
    sdata[tid] = sum;
    __syncthreads();
    
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }
    
    if (tid == 0) {
        partial_sums[blockIdx.x] = sdata[0];
    }
}

__global__ void sgdUpdateKernel(float* weights, const float* grads,
                                int size, float lr) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < size) {
        weights[idx] -= lr * grads[idx];
    }
}

// ==================== GPU AUTOENCODER CLASS ====================
class GPUAutoencoder {
private:
    // Layer 
    ConvLayer conv1, conv2, conv3, conv4, conv5;
    PoolLayer pool1, pool2;
    UpsampleLayer up1, up2;
    
    // Device weights
    float *d_conv1_weights, *d_conv1_bias;
    float *d_conv2_weights, *d_conv2_bias;
    float *d_conv3_weights, *d_conv3_bias;
    float *d_conv4_weights, *d_conv4_bias;
    float *d_conv5_weights, *d_conv5_bias;
    
    // Device- gradients
    float *d_conv1_weight_grad, *d_conv1_bias_grad;
    float *d_conv2_weight_grad, *d_conv2_bias_grad;
    float *d_conv3_weight_grad, *d_conv3_bias_grad;
    float *d_conv4_weight_grad, *d_conv4_bias_grad;
    float *d_conv5_weight_grad, *d_conv5_bias_grad;
    
    // Device activations
    float *d_input, *d_enc1, *d_enc1_pool;
    float *d_enc2, *d_latent;
    float *d_dec1, *d_dec1_up;
    float *d_dec2, *d_dec2_up;
    float *d_output;
    
    // Device backward
    float *d_grad_output, *d_grad_dec2_up, *d_grad_dec2;
    float *d_grad_dec1_up, *d_grad_dec1, *d_grad_latent;
    float *d_grad_enc2, *d_grad_enc1_pool, *d_grad_enc1;
    
    // Pooling masks
    int *d_pool1_mask, *d_pool2_mask;
    
    int conv1_h, conv1_w, p1_h, p1_w;
    int conv2_h, conv2_w, latent_h, latent_w;
    int conv3_h, conv3_w, u1_h, u1_w;
    int conv4_h, conv4_w, u2_h, u2_w;
    int out_h, out_w;
    
    void initWeights(ConvLayer& layer) {
        random_device rd;
        mt19937 gen(rd());
        
        float fan_in = static_cast<float>(layer.in_channels * layer.kernel_size * layer.kernel_size);
        float std = sqrt(2.0f / max(1.0f, fan_in));
        normal_distribution<float> dist(0.0f, std);

        int weight_size = layer.out_channels * layer.in_channels * 
                         layer.kernel_size * layer.kernel_size;
        
        layer.weights.resize(weight_size);
        layer.weight_grad.assign(weight_size, 0.0f);

        for (auto& w : layer.weights) {
            w = dist(gen);
        }

        layer.bias.assign(layer.out_channels, 0.0f);
        layer.bias_grad.assign(layer.out_channels, 0.0f);
    }
    
    void allocateDeviceMemory() {
        // Weights
        CHECK(cudaMalloc(&d_conv1_weights, conv1.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv1_bias, conv1.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv2_weights, conv2.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv2_bias, conv2.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv3_weights, conv3.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv3_bias, conv3.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv4_weights, conv4.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv4_bias, conv4.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv5_weights, conv5.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv5_bias, conv5.bias.size() * sizeof(float)));
        
        // Gradients
        CHECK(cudaMalloc(&d_conv1_weight_grad, conv1.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv1_bias_grad, conv1.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv2_weight_grad, conv2.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv2_bias_grad, conv2.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv3_weight_grad, conv3.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv3_bias_grad, conv3.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv4_weight_grad, conv4.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv4_bias_grad, conv4.bias.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv5_weight_grad, conv5.weights.size() * sizeof(float)));
        CHECK(cudaMalloc(&d_conv5_bias_grad, conv5.bias.size() * sizeof(float)));
        
        // Activations 
        CHECK(cudaMalloc(&d_input, 32 * 32 * 3 * sizeof(float)));
        CHECK(cudaMalloc(&d_enc1, 32 * 32 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_enc1_pool, 16 * 16 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_enc2, 16 * 16 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_latent, 8 * 8 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_dec1, 8 * 8 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_dec1_up, 16 * 16 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_dec2, 16 * 16 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_dec2_up, 32 * 32 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_output, 32 * 32 * 3 * sizeof(float)));
        
        // Backward
        CHECK(cudaMalloc(&d_grad_output, 32 * 32 * 3 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_dec2_up, 32 * 32 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_dec2, 16 * 16 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_dec1_up, 16 * 16 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_dec1, 8 * 8 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_latent, 8 * 8 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_enc2, 16 * 16 * 128 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_enc1_pool, 16 * 16 * 256 * sizeof(float)));
        CHECK(cudaMalloc(&d_grad_enc1, 32 * 32 * 256 * sizeof(float)));
        
        // Pooling masks
        CHECK(cudaMalloc(&d_pool1_mask, 16 * 16 * 256 * sizeof(int)));
        CHECK(cudaMalloc(&d_pool2_mask, 8 * 8 * 128 * sizeof(int)));
    }
    
    void copyWeightsToDevice() {
        CHECK(cudaMemcpy(d_conv1_weights, conv1.weights.data(), 
                        conv1.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv1_bias, conv1.bias.data(), 
                        conv1.bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv2_weights, conv2.weights.data(), 
                        conv2.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv2_bias, conv2.bias.data(), 
                        conv2.bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv3_weights, conv3.weights.data(), 
                        conv3.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv3_bias, conv3.bias.data(), 
                        conv3.bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv4_weights, conv4.weights.data(), 
                        conv4.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv4_bias, conv4.bias.data(), 
                        conv4.bias.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv5_weights, conv5.weights.data(), 
                        conv5.weights.size() * sizeof(float), cudaMemcpyHostToDevice));
        CHECK(cudaMemcpy(d_conv5_bias, conv5.bias.data(), 
                        conv5.bias.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    
    void copyWeightsToHost() {
        CHECK(cudaMemcpy(conv1.weights.data(), d_conv1_weights,
                        conv1.weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv1.bias.data(), d_conv1_bias,
                        conv1.bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv2.weights.data(), d_conv2_weights,
                        conv2.weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv2.bias.data(), d_conv2_bias,
                        conv2.bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv3.weights.data(), d_conv3_weights,
                        conv3.weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv3.bias.data(), d_conv3_bias,
                        conv3.bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv4.weights.data(), d_conv4_weights,
                        conv4.weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv4.bias.data(), d_conv4_bias,
                        conv4.bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv5.weights.data(), d_conv5_weights,
                        conv5.weights.size() * sizeof(float), cudaMemcpyDeviceToHost));
        CHECK(cudaMemcpy(conv5.bias.data(), d_conv5_bias,
                        conv5.bias.size() * sizeof(float), cudaMemcpyDeviceToHost));
    }
    
    void freeDeviceMemory() {
        cudaFree(d_conv1_weights); cudaFree(d_conv1_bias);
        cudaFree(d_conv2_weights); cudaFree(d_conv2_bias);
        cudaFree(d_conv3_weights); cudaFree(d_conv3_bias);
        cudaFree(d_conv4_weights); cudaFree(d_conv4_bias);
        cudaFree(d_conv5_weights); cudaFree(d_conv5_bias);
        
        cudaFree(d_conv1_weight_grad); cudaFree(d_conv1_bias_grad);
        cudaFree(d_conv2_weight_grad); cudaFree(d_conv2_bias_grad);
        cudaFree(d_conv3_weight_grad); cudaFree(d_conv3_bias_grad);
        cudaFree(d_conv4_weight_grad); cudaFree(d_conv4_bias_grad);
        cudaFree(d_conv5_weight_grad); cudaFree(d_conv5_bias_grad);
        
        cudaFree(d_input); cudaFree(d_enc1); cudaFree(d_enc1_pool);
        cudaFree(d_enc2); cudaFree(d_latent); cudaFree(d_dec1);
        cudaFree(d_dec1_up); cudaFree(d_dec2); cudaFree(d_dec2_up);
        cudaFree(d_output);
        
        cudaFree(d_grad_output); cudaFree(d_grad_dec2_up); cudaFree(d_grad_dec2);
        cudaFree(d_grad_dec1_up); cudaFree(d_grad_dec1); cudaFree(d_grad_latent);
        cudaFree(d_grad_enc2); cudaFree(d_grad_enc1_pool); cudaFree(d_grad_enc1);
        
        cudaFree(d_pool1_mask); cudaFree(d_pool2_mask);
    }
    
    void convForward(const float* input, int H, int W, int in_ch,
                     float* d_weights, float* d_bias, int out_ch,
                     int k, int s, int p, float* output,
                     int& out_H, int& out_W) {
        out_H = (H + 2 * p - k) / s + 1;
        out_W = (W + 2 * p - k) / s + 1;

        dim3 blockSize(16, 16);
        dim3 gridSize((out_W + blockSize.x - 1) / blockSize.x,
                      (out_H + blockSize.y - 1) / blockSize.y,
                      out_ch);

        conv2dKernel<<<gridSize, blockSize>>>(input, H, W, in_ch,
                                              d_weights, d_bias,
                                              out_ch, k, s, p,
                                              output, out_H, out_W);
        CHECK(cudaDeviceSynchronize());
    }
    
    void reluForward(float* data, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;
        reluKernel<<<gridSize, blockSize>>>(data, size);
        CHECK(cudaDeviceSynchronize());
    }
    
    void maxpoolForward(const float* input, int H, int W, int channels,
                        int pool_size, int stride, float* output,
                        int* mask, int& out_H, int& out_W) {
        out_H = (H - pool_size) / stride + 1;
        out_W = (W - pool_size) / stride + 1;

        dim3 blockSize(16, 16);
        dim3 gridSize((out_W + blockSize.x - 1) / blockSize.x,
                      (out_H + blockSize.y - 1) / blockSize.y,
                      channels);

        maxpool2dKernel<<<gridSize, blockSize>>>(input, H, W, channels,
                                                 pool_size, stride,
                                                 output, mask,
                                                 out_H, out_W);
        CHECK(cudaDeviceSynchronize());
    }
    
    void upsampleForward(const float* input, int H, int W, int channels,
                         int scale, float* output, int& out_H, int& out_W) {
        out_H = H * scale;
        out_W = W * scale;

        dim3 blockSize(16, 16);
        dim3 gridSize((out_W + blockSize.x - 1) / blockSize.x,
                      (out_H + blockSize.y - 1) / blockSize.y,
                      channels);

        upsample2dKernel<<<gridSize, blockSize>>>(input, H, W, channels,
                                                  scale, output, out_H, out_W);
        CHECK(cudaDeviceSynchronize());
    }
    
    void convBackward(const float* input, int H, int W, int in_ch,
                      const float* grad_out, int out_H, int out_W,
                      float* d_weights, float* d_weight_grad,
                      float* d_bias_grad, int out_ch, int k, int s, int p,
                      float* grad_input) {
        // Weight gradients
        dim3 blockSize(256);
        dim3 gridSize((k * k + blockSize.x - 1) / blockSize.x, in_ch, out_ch);
        conv2dBackwardWeightsKernel<<<gridSize, blockSize>>>(
            input, H, W, in_ch, grad_out, out_H, out_W, out_ch,
            d_weight_grad, k, s, p);
        CHECK(cudaDeviceSynchronize());
        
        // Bias gradients
        int biasBlock = 256;
        int biasGrid = (out_ch + biasBlock - 1) / biasBlock;
        conv2dBackwardBiasKernel<<<biasGrid, biasBlock>>>(
            grad_out, out_H, out_W, out_ch, d_bias_grad);
        CHECK(cudaDeviceSynchronize());
        
        // Input gradients
        if (grad_input) {
            dim3 inputBlock(16, 16);
            dim3 inputGrid((W + inputBlock.x - 1) / inputBlock.x,
                          (H + inputBlock.y - 1) / inputBlock.y, in_ch);
            conv2dBackwardInputKernel<<<inputGrid, inputBlock>>>(
                grad_out, out_H, out_W, out_ch, d_weights, in_ch, k, s, p,
                grad_input, H, W);
            CHECK(cudaDeviceSynchronize());
        }
    }
    
    void reluBackward(const float* input, const float* grad_out,
                      float* grad_input, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;
        reluBackwardKernel<<<gridSize, blockSize>>>(input, grad_out, grad_input, size);
        CHECK(cudaDeviceSynchronize());
    }
    
    void maxpoolBackward(const int* mask, int H, int W, int channels,
                         const float* grad_out, float* grad_input,
                         int out_H, int out_W) {
        CHECK(cudaMemset(grad_input, 0, H * W * channels * sizeof(float)));
        
        const int MAX_CHANNELS_PER_LAUNCH = 1024;
        for (int base = 0; base < channels; base += MAX_CHANNELS_PER_LAUNCH) {
            int chunk_size = min(MAX_CHANNELS_PER_LAUNCH, channels - base);
            
            dim3 blockSize(16, 16);
            dim3 gridSize((out_W + blockSize.x - 1) / blockSize.x,
                         (out_H + blockSize.y - 1) / blockSize.y,
                         chunk_size);
            
            maxpool2dBackwardKernel<<<gridSize, blockSize>>>(
                mask, H, W, channels, grad_out, grad_input,
                out_H, out_W, base);
            CHECK(cudaDeviceSynchronize());
        }
    }
    
    void upsampleBackward(const float* grad_out, int out_H, int out_W,
                          int channels, int scale, float* grad_input,
                          int in_H, int in_W) {
        CHECK(cudaMemset(grad_input, 0, in_H * in_W * channels * sizeof(float)));
        
        const int MAX_CHANNELS_PER_LAUNCH = 1024;
        for (int base = 0; base < channels; base += MAX_CHANNELS_PER_LAUNCH) {
            int chunk_size = min(MAX_CHANNELS_PER_LAUNCH, channels - base);
            
            dim3 blockSize(16, 16);
            dim3 gridSize((out_W + blockSize.x - 1) / blockSize.x,
                         (out_H + blockSize.y - 1) / blockSize.y,
                         chunk_size);
            
            upsample2dBackwardKernel<<<gridSize, blockSize>>>(
                grad_out, out_H, out_W, channels, scale, grad_input,
                in_H, in_W, base);
            CHECK(cudaDeviceSynchronize());
        }
    }
    
    float mseLoss(const float* pred, const float* target, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;

        float* d_partial_sums;
        CHECK(cudaMalloc(&d_partial_sums, gridSize * sizeof(float)));

        mseLossKernel<<<gridSize, blockSize, blockSize * sizeof(float)>>>(
            pred, target, d_partial_sums, size);
        CHECK(cudaDeviceSynchronize());

        vector<float> h_partial_sums(gridSize);
        CHECK(cudaMemcpy(h_partial_sums.data(), d_partial_sums,
                         gridSize * sizeof(float), cudaMemcpyDeviceToHost));

        float total_sum = 0.0f;
        for (float sum : h_partial_sums) {
            total_sum += sum;
        }

        CHECK(cudaFree(d_partial_sums));

        return total_sum / size;
    }
    
    void mseLossBackward(const float* pred, const float* target,
                         float* grad, int size) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;

        mseLossBackwardKernel<<<gridSize, blockSize>>>(
            pred, target, grad, size);
        CHECK(cudaDeviceSynchronize());
    }
    
    void updateWeightsGPU(float* d_weights, float* d_grads, int size, float lr) {
        int blockSize = 256;
        int gridSize = (size + blockSize - 1) / blockSize;
        sgdUpdateKernel<<<gridSize, blockSize>>>(d_weights, d_grads, size, lr);
        CHECK(cudaDeviceSynchronize());
    }

    // save and load layers    
    void saveLayerToFile(ofstream& file, const ConvLayer& layer, const string& layer_name) {
        file.write((char*)&layer.in_channels, sizeof(int));
        file.write((char*)&layer.out_channels, sizeof(int));
        file.write((char*)&layer.kernel_size, sizeof(int));
        file.write((char*)&layer.stride, sizeof(int));
        file.write((char*)&layer.padding, sizeof(int));
        
        int wsize = layer.weights.size();
        file.write((char*)&wsize, sizeof(int));
        file.write((char*)layer.weights.data(), wsize * sizeof(float));
        
        int bsize = layer.bias.size();
        file.write((char*)&bsize, sizeof(int));
        file.write((char*)layer.bias.data(), bsize * sizeof(float));
        
        cout << "  - " << layer_name << ": " << wsize << " weights, " 
             << bsize << " biases" << endl;
    }

    bool loadLayerFromFile(ifstream& file, ConvLayer& layer, const string& layer_name) {
        int in_ch, out_ch, k, s, p;
        file.read((char*)&in_ch, sizeof(int));
        file.read((char*)&out_ch, sizeof(int));
        file.read((char*)&k, sizeof(int));
        file.read((char*)&s, sizeof(int));
        file.read((char*)&p, sizeof(int));
        
        if (in_ch != layer.in_channels || out_ch != layer.out_channels ||
            k != layer.kernel_size || s != layer.stride || p != layer.padding) {
            cerr << "ERROR: Layer metadata mismatch for " << layer_name << endl;
            return false;
        }
        
        int wsize;
        file.read((char*)&wsize, sizeof(int));
        layer.weights.resize(wsize);
        file.read((char*)layer.weights.data(), wsize * sizeof(float));
        
        int bsize;
        file.read((char*)&bsize, sizeof(int));
        layer.bias.resize(bsize);
        file.read((char*)layer.bias.data(), bsize * sizeof(float));
        
        layer.weight_grad.assign(wsize, 0.0f);
        layer.bias_grad.assign(bsize, 0.0f);
        
        cout << "  - " << layer_name << ": " << wsize << " weights, " 
             << bsize << " biases loaded" << endl;
        return true;
    }

public:
    GPUAutoencoder() {
        conv1 = {3, 256, 3, 1, 1};    
        pool1 = {2, 2};                
        conv2 = {256, 128, 3, 1, 1};   
        pool2 = {2, 2};                
        conv3 = {128, 128, 3, 1, 1};   
        up1 = {2};                      
        conv4 = {128, 256, 3, 1, 1};  
        up2 = {2};                      
        conv5 = {256, 3, 3, 1, 1};    

        initWeights(conv1);
        initWeights(conv2);
        initWeights(conv3);
        initWeights(conv4);
        initWeights(conv5);

        allocateDeviceMemory();
        copyWeightsToDevice();

        cout << "GPU Autoencoder initialized" << endl;
        cout << "Total parameters: " << getTotalParams() << endl;
    }
    
    ~GPUAutoencoder() {
        freeDeviceMemory();
    }
    
    int getTotalParams() const {
        int total = 0;
        total += (int)conv1.weights.size() + (int)conv1.bias.size();
        total += (int)conv2.weights.size() + (int)conv2.bias.size();
        total += (int)conv3.weights.size() + (int)conv3.bias.size();
        total += (int)conv4.weights.size() + (int)conv4.bias.size();
        total += (int)conv5.weights.size() + (int)conv5.bias.size();
        return total;
    }
    
    vector<float> forward(const vector<float>& input) {
        CHECK(cudaMemcpy(d_input, input.data(), 
                        input.size() * sizeof(float), cudaMemcpyHostToDevice));
        
        // Encoder
        convForward(d_input, 32, 32, 3, d_conv1_weights, d_conv1_bias,
                    256, 3, 1, 1, d_enc1, conv1_h, conv1_w);
        reluForward(d_enc1, conv1_h * conv1_w * 256);
        maxpoolForward(d_enc1, conv1_h, conv1_w, 256, 2, 2,
                       d_enc1_pool, d_pool1_mask, p1_h, p1_w);
        
        convForward(d_enc1_pool, p1_h, p1_w, 256, d_conv2_weights, d_conv2_bias,
                    128, 3, 1, 1, d_enc2, conv2_h, conv2_w);
        reluForward(d_enc2, conv2_h * conv2_w * 128);
        maxpoolForward(d_enc2, conv2_h, conv2_w, 128, 2, 2,
                       d_latent, d_pool2_mask, latent_h, latent_w);
        
        // Decoder
        convForward(d_latent, latent_h, latent_w, 128, d_conv3_weights, d_conv3_bias,
                    128, 3, 1, 1, d_dec1, conv3_h, conv3_w);
        reluForward(d_dec1, conv3_h * conv3_w * 128);
        upsampleForward(d_dec1, conv3_h, conv3_w, 128, 2, d_dec1_up, u1_h, u1_w);
        
        convForward(d_dec1_up, u1_h, u1_w, 128, d_conv4_weights, d_conv4_bias,
                    256, 3, 1, 1, d_dec2, conv4_h, conv4_w);
        reluForward(d_dec2, conv4_h * conv4_w * 256);
        upsampleForward(d_dec2, conv4_h, conv4_w, 256, 2, d_dec2_up, u2_h, u2_w);
        
        convForward(d_dec2_up, u2_h, u2_w, 256, d_conv5_weights, d_conv5_bias,
                    3, 3, 1, 1, d_output, out_h, out_w);
        
        vector<float> output(32 * 32 * 3);
        CHECK(cudaMemcpy(output.data(), d_output,
                        output.size() * sizeof(float), cudaMemcpyDeviceToHost));
        
        return output;
    }
    
    vector<float> extractFeatures(const vector<float>& input) {
        CHECK(cudaMemcpy(d_input, input.data(), 
                        input.size() * sizeof(float), cudaMemcpyHostToDevice));
        
        // Encoder only
        convForward(d_input, 32, 32, 3, d_conv1_weights, d_conv1_bias,
                    256, 3, 1, 1, d_enc1, conv1_h, conv1_w);
        reluForward(d_enc1, conv1_h * conv1_w * 256);
        maxpoolForward(d_enc1, conv1_h, conv1_w, 256, 2, 2,
                       d_enc1_pool, d_pool1_mask, p1_h, p1_w);
        
        convForward(d_enc1_pool, p1_h, p1_w, 256, d_conv2_weights, d_conv2_bias,
                    128, 3, 1, 1, d_enc2, conv2_h, conv2_w);
        reluForward(d_enc2, conv2_h * conv2_w * 128);
        maxpoolForward(d_enc2, conv2_h, conv2_w, 128, 2, 2,
                       d_latent, d_pool2_mask, latent_h, latent_w);
        
        vector<float> features(latent_h * latent_w * 128);
        CHECK(cudaMemcpy(features.data(), d_latent,
                        features.size() * sizeof(float), cudaMemcpyDeviceToHost));
        
        return features;
    }
    
    void backward(const vector<float>& input, const vector<float>& target) {
        forward(input);
        
        float* d_target;
        CHECK(cudaMalloc(&d_target, target.size() * sizeof(float)));
        CHECK(cudaMemcpy(d_target, target.data(),
                        target.size() * sizeof(float), cudaMemcpyHostToDevice));
        
        CHECK(cudaMemset(d_conv1_weight_grad, 0, conv1.weights.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv1_bias_grad, 0, conv1.bias.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv2_weight_grad, 0, conv2.weights.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv2_bias_grad, 0, conv2.bias.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv3_weight_grad, 0, conv3.weights.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv3_bias_grad, 0, conv3.bias.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv4_weight_grad, 0, conv4.weights.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv4_bias_grad, 0, conv4.bias.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv5_weight_grad, 0, conv5.weights.size() * sizeof(float)));
        CHECK(cudaMemset(d_conv5_bias_grad, 0, conv5.bias.size() * sizeof(float)));
        
        // Compute loss gradient
        mseLossBackward(d_output, d_target, d_grad_output, 32 * 32 * 3);
        
        // Backward decoder
        convBackward(d_dec2_up, u2_h, u2_w, 256, d_grad_output, out_h, out_w,
                     d_conv5_weights, d_conv5_weight_grad, d_conv5_bias_grad,
                     3, 3, 1, 1, d_grad_dec2_up);
        
        upsampleBackward(d_grad_dec2_up, u2_h, u2_w, 256, 2,
                         d_grad_dec2, conv4_h, conv4_w);
        
        reluBackward(d_dec2, d_grad_dec2, d_grad_dec2, conv4_h * conv4_w * 256);
        
        convBackward(d_dec1_up, u1_h, u1_w, 128, d_grad_dec2, conv4_h, conv4_w,
                     d_conv4_weights, d_conv4_weight_grad, d_conv4_bias_grad,
                     256, 3, 1, 1, d_grad_dec1_up);
        
        upsampleBackward(d_grad_dec1_up, u1_h, u1_w, 128, 2,
                         d_grad_dec1, conv3_h, conv3_w);
        
        reluBackward(d_dec1, d_grad_dec1, d_grad_dec1, conv3_h * conv3_w * 128);
        
        convBackward(d_latent, latent_h, latent_w, 128, d_grad_dec1, conv3_h, conv3_w,
                     d_conv3_weights, d_conv3_weight_grad, d_conv3_bias_grad,
                     128, 3, 1, 1, d_grad_latent);
        
        // Backward encoder
        maxpoolBackward(d_pool2_mask, conv2_h, conv2_w, 128,
                        d_grad_latent, d_grad_enc2, latent_h, latent_w);
        
        reluBackward(d_enc2, d_grad_enc2, d_grad_enc2, conv2_h * conv2_w * 128);
        
        convBackward(d_enc1_pool, p1_h, p1_w, 256, d_grad_enc2, conv2_h, conv2_w,
                     d_conv2_weights, d_conv2_weight_grad, d_conv2_bias_grad,
                     128, 3, 1, 1, d_grad_enc1_pool);
        
        maxpoolBackward(d_pool1_mask, conv1_h, conv1_w, 256,
                        d_grad_enc1_pool, d_grad_enc1, p1_h, p1_w);
        
        reluBackward(d_enc1, d_grad_enc1, d_grad_enc1, conv1_h * conv1_w * 256);
        
        convBackward(d_input, 32, 32, 3, d_grad_enc1, conv1_h, conv1_w,
                     d_conv1_weights, d_conv1_weight_grad, d_conv1_bias_grad,
                     256, 3, 1, 1, nullptr);
        
        CHECK(cudaFree(d_target));
    }
    
    void updateWeights(float learning_rate, int batch_size) {
        float lr = learning_rate / batch_size;
        
        updateWeightsGPU(d_conv1_weights, d_conv1_weight_grad, conv1.weights.size(), lr);
        updateWeightsGPU(d_conv1_bias, d_conv1_bias_grad, conv1.bias.size(), lr);
        updateWeightsGPU(d_conv2_weights, d_conv2_weight_grad, conv2.weights.size(), lr);
        updateWeightsGPU(d_conv2_bias, d_conv2_bias_grad, conv2.bias.size(), lr);
        updateWeightsGPU(d_conv3_weights, d_conv3_weight_grad, conv3.weights.size(), lr);
        updateWeightsGPU(d_conv3_bias, d_conv3_bias_grad, conv3.bias.size(), lr);
        updateWeightsGPU(d_conv4_weights, d_conv4_weight_grad, conv4.weights.size(), lr);
        updateWeightsGPU(d_conv4_bias, d_conv4_bias_grad, conv4.bias.size(), lr);
        updateWeightsGPU(d_conv5_weights, d_conv5_weight_grad, conv5.weights.size(), lr);
        updateWeightsGPU(d_conv5_bias, d_conv5_bias_grad, conv5.bias.size(), lr);
    }
    
    void train(const vector<Image>& images, int epochs, int batch_size, float learning_rate) {
        cout << "\n=== Training Autoencoder By GPU ===" << endl;
        cout << "Epochs: " << epochs << ", Batch size: " << batch_size 
             << ", Learning rate: " << learning_rate << endl;

        size_t train_size = images.size();

        for (int epoch = 0; epoch < epochs; epoch++) {
            auto epoch_start = chrono::high_resolution_clock::now();

            float total_loss = 0.0f;
            int num_batches = 0;

            for (size_t i = 0; i < train_size; i += batch_size) {
                size_t batch_end = min(i + batch_size, train_size);
                int current_batch_size = static_cast<int>(batch_end - i);

                for (size_t j = i; j < batch_end; j++) {
                    vector<float> reconstructed = forward(images[j].data);
                    
                    // Compute loss
                    float loss = 0.0f;
                    for (size_t k = 0; k < reconstructed.size(); k++) {
                        float diff = reconstructed[k] - images[j].data[k];
                        loss += diff * diff;
                    }
                    loss /= reconstructed.size();
                    total_loss += loss;

                    backward(images[j].data, images[j].data);
                }

                updateWeights(learning_rate, current_batch_size);
                num_batches++;

                if (num_batches % 50 == 0) {
                    float avg_batch_loss = total_loss / (num_batches * batch_size);
                    cout << "  Batch " << num_batches << "/"
                         << (train_size / batch_size)
                         << " - Avg Loss: " << avg_batch_loss << endl;
                }
            }

            auto epoch_end = chrono::high_resolution_clock::now();
            auto duration = chrono::duration_cast<chrono::seconds>(epoch_end - epoch_start);

            float avg_loss = total_loss / train_size;

            cout << "Epoch " << (epoch + 1) << "/" << epochs
                 << " - Loss: " << avg_loss
                 << " - Time: " << duration.count() << "s" << endl;
        }
    }
    
    bool saveWeights(const string& filename) {
        copyWeightsToHost();
        
        ofstream file(filename, ios::binary);
        if (!file) {
            cerr << "Failed to open file for writing: " << filename << endl;
            return false;
        }

        cout << "\nSaving model weights to: " << filename << endl;

        saveLayerToFile(file, conv1, "Conv1");
        saveLayerToFile(file, conv2, "Conv2");
        saveLayerToFile(file, conv3, "Conv3");
        saveLayerToFile(file, conv4, "Conv4");
        saveLayerToFile(file, conv5, "Conv5");

        file.close();
        cout << "Weights saved successfully!" << endl;
        return true;
    }

    bool loadWeights(const string& filename) {
        ifstream file(filename, ios::binary);
        if (!file) {
            cerr << "Failed to open file for reading: " << filename << endl;
            return false;
        }

        cout << "\nLoading model weights from: " << filename << endl;

        if (!loadLayerFromFile(file, conv1, "Conv1")) { file.close(); return false; }
        if (!loadLayerFromFile(file, conv2, "Conv2")) { file.close(); return false; }
        if (!loadLayerFromFile(file, conv3, "Conv3")) { file.close(); return false; }
        if (!loadLayerFromFile(file, conv4, "Conv4")) { file.close(); return false; }
        if (!loadLayerFromFile(file, conv5, "Conv5")) { file.close(); return false; }

        file.close();
        
        copyWeightsToDevice();
        
        cout << "Weights loaded successfully!" << endl;
        return true;
    }

    bool saveTrainFeatures(const string& filename,
                       const vector<vector<float>>& features,
                       const vector<int>& labels) {
        ofstream file(filename, ios::binary);
        if (!file) {
            cerr << "Failed to save train features: " << filename << endl;
            return false;
        }

        cout << "\nSaving TRAIN features to: " << filename << endl;

        int num = (int)features.size();
        file.write((char*)&num, sizeof(int));

        for (size_t i = 0; i < features.size(); i++) {
            int label = labels[i];
            file.write((char*)&label, sizeof(int));

            int feature_size = (int)features[i].size();
            file.write((char*)&feature_size, sizeof(int));
            file.write((char*)features[i].data(), feature_size * sizeof(float));
        }

        file.close();
        cout << "Saved " << num << " train samples.\n";
        return true;
    }

    bool saveTestFeatures(const string& filename,
                      const vector<vector<float>>& features,
                      const vector<int>& labels) {
        ofstream file(filename, ios::binary);
        if (!file) {
            cerr << "Failed to save test features: " << filename << endl;
            return false;
        }

        cout << "\nSaving TEST features to: " << filename << endl;

        int num = (int)features.size();
        file.write((char*)&num, sizeof(int));

        for (size_t i = 0; i < features.size(); i++) {
            int label = labels[i];
            file.write((char*)&label, sizeof(int));

            int feature_size = (int)features[i].size();
            file.write((char*)&feature_size, sizeof(int));
            file.write((char*)features[i].data(), feature_size * sizeof(float));
        }

        file.close();
        cout << "Saved " << num << " test samples.\n";
        return true;
    }
};

// ==================== MAIN ====================
void printUsage(const char* program_name) {
    cout << "\nUsage:" << endl;
    cout << "  " << program_name << " <action> <dataset_path> <weights_path>" << endl;
    cout << "\nAction:" << endl;
    cout << "  train    - Train autoencoder and save weights" << endl;
    cout << "  extract  - Load weights and extract features for SVM" << endl;
    cout << "  test     - Test reconstruction quality" << endl;
    cout << endl;
}

int main(int argc, char* argv[]) {
    cout << "CIFAR-10 GPU Convolutional Autoencoder" << endl;
    cout << "=======================================" << endl;

    // Check arguments
    if (argc != 4) {
        cerr << "ERROR: Invalid number of arguments!" << endl;
        printUsage(argv[0]);
        return 1;
    }

    string action = argv[1];
    string dataset_path = argv[2];
    string weights_path = argv[3];

    // Validate action
    if (action != "train" && action != "extract" && action != "test") {
        cerr << "ERROR: Invalid action '" << action << "'" << endl;
        printUsage(argv[0]);
        return 1;
    }

    // Check CUDA availability
    int deviceCount = 0;
    cudaError_t error = cudaGetDeviceCount(&deviceCount);
    if (error != cudaSuccess || deviceCount == 0) {
        cerr << "ERROR: No CUDA-capable GPU found!" << endl;
        return 1;
    }
    
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    cout << "Using GPU: " << prop.name << endl;
    cout << "Compute Capability: " << prop.major << "." << prop.minor << endl;

    // Load dataset
    CIFAR10Dataset dataset;
    if (!dataset.loadDataset(dataset_path)) {
        cerr << "Failed to load dataset from: " << dataset_path << endl;
        return 1;
    }

    const auto& train_images = dataset.getTrainImages();
    const auto& test_images = dataset.getTestImages();

    // Create autoencoder
    GPUAutoencoder autoencoder;

    // Execute based on action
    if (action == "train") {
        cout << "\n=== MODE: TRAINING GPU ===" << endl;
        
        auto start = chrono::high_resolution_clock::now();
        
        // Train
        autoencoder.train(train_images, 5, 32, 0.001f);
        
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::seconds>(end - start);
        
        // Save weights
        if (!autoencoder.saveWeights(weights_path)) {
            cerr << "Failed to save weights!" << endl;
            return 1;
        }
        
        cout << "\n=== Training Complete ===" << endl;
        cout << "Total training time: " << duration.count() << "s" << endl;
        cout << "Weights saved to: " << weights_path << endl;
    }
    else if (action == "extract") {
        cout << "\n=== MODE: FEATURE EXTRACTION GPU ===" << endl;
        
        // Load weights
        if (!autoencoder.loadWeights(weights_path)) {
            cerr << "Failed to load weights!" << endl;
            return 1;
        }
        
        cout << "\nExtracting features" << endl;
        auto start = chrono::high_resolution_clock::now();
        
        vector<vector<float>> train_features;
        vector<int> train_labels;
        
        cout << "Processing training images" << endl;
        for (size_t i = 0; i < train_images.size(); i++) {
            vector<float> features = autoencoder.extractFeatures(train_images[i].data);
            train_features.push_back(features);
            train_labels.push_back(train_images[i].label);
            
            if ((i + 1) % 5000 == 0) {
                cout << "  " << (i + 1) << "/" << train_images.size() << " images processed" << endl;
            }
        }
        
        vector<vector<float>> test_features;
        vector<int> test_labels;
        
        cout << "Processing test images" << endl;
        for (size_t i = 0; i < test_images.size(); i++) {
            vector<float> features = autoencoder.extractFeatures(test_images[i].data);
            test_features.push_back(features);
            test_labels.push_back(test_images[i].label);
            
            if ((i + 1) % 1000 == 0) {
                cout << "  " << (i + 1) << "/" << test_images.size() << " images processed" << endl;
            }
        }
        
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::seconds>(end - start);
        
        cout << "\n=== Feature Extraction Complete ===" << endl;
        cout << "Extraction time: " << duration.count() << "s" << endl;
        cout << "Feature dimension: " << train_features[0].size() << endl;
        
        // Save features
        string train_file = "cifar10_train_features.bin";
        string test_file  = "cifar10_test_features.bin";

        autoencoder.saveTrainFeatures(train_file, train_features, train_labels);
        autoencoder.saveTestFeatures(test_file, test_features, test_labels);

        cout << "Train features saved to: " << train_file << endl;
        cout << "Test features saved to:  " << test_file << endl;
    }
    else if (action == "test") {
        cout << "\n=== MODE: RECONSTRUCTION TEST GPU ===" << endl;
        
        // Load weights
        if (!autoencoder.loadWeights(weights_path)) {
            cerr << "Failed to load weights!" << endl;
            return 1;
        }
        
        cout << "\nTesting reconstruction quality" << endl;
        float total_loss = 0.0f;
        int num_samples = std::min(1000, (int)test_images.size());
        
        for (int i = 0; i < num_samples; i++) {
            vector<float> reconstructed = autoencoder.forward(test_images[i].data);
            
            float loss = 0.0f;
            for (size_t k = 0; k < reconstructed.size(); k++) {
                float diff = reconstructed[k] - test_images[i].data[k];
                loss += diff * diff;
            }
            loss /= reconstructed.size();
            total_loss += loss;
            
            if ((i + 1) % 100 == 0) {
                cout << "  " << (i + 1) << "/" << num_samples << " images tested" << endl;
            }
        }
        
        float avg_loss = total_loss / num_samples;
        
        cout << "\n=== Reconstruction Test Results ===" << endl;
        cout << "Tested on " << num_samples << " images" << endl;
        cout << "Average reconstruction loss (MSE): " << avg_loss << endl;
    }

    return 0;
}