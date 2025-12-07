#include <iostream>
#include <vector>
#include <cmath>
#include <random>
#include <fstream>
#include <algorithm>
#include <chrono>
#include <cstring>

using namespace std;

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

        // Load train dataset
        for (int i = 1; i <= 5; i++) {
            string filename = data_path + "/data_batch_" + to_string(i) + ".bin";
            if (!loadBatch(filename, train_images)) {
                return false;
            }
        }

        // Load test dataset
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

    void shuffle() {
        random_device rd;
        mt19937 g(rd());
        std::shuffle(train_images.begin(), train_images.end(), g);
    }
};

// ==================== NEURAL NETWORK OPERATIONS ====================
class NeuralOps {
public:
    // Convolution
    static void conv2d(const vector<float>& input, int H, int W, int in_ch,
                      const ConvLayer& layer, vector<float>& output,
                      int& out_H, int& out_W, bool useDevice=false) {
        if(!useDevice) {
            int k = layer.kernel_size;
            int s = layer.stride;
            int p = layer.padding;
            int out_ch = layer.out_channels;

            out_H = (H + 2 * p - k) / s + 1;
            out_W = (W + 2 * p - k) / s + 1;

            output.assign(out_H * out_W * out_ch, 0.0f);

            for (int oc = 0; oc < out_ch; oc++) {
                for (int oh = 0; oh < out_H; oh++) {
                    for (int ow = 0; ow < out_W; ow++) {
                        float sum = layer.bias[oc];

                        for (int ic = 0; ic < in_ch; ic++) {
                            for (int kh = 0; kh < k; kh++) {
                                for (int kw = 0; kw < k; kw++) {
                                    int ih = oh * s + kh - p;
                                    int iw = ow * s + kw - p;

                                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                        int input_idx = (ih * W + iw) * in_ch + ic;
                                        int weight_idx = ((oc * in_ch + ic) * k + kh) * k + kw;
                                        sum += input[input_idx] * layer.weights[weight_idx];
                                    }
                                }
                            }
                        }

                        int output_idx = (oh * out_W + ow) * out_ch + oc;
                        output[output_idx] = sum;
                    }
                }
            }
        }
    }

    // ReLU 
    static void relu(vector<float>& data) {
        for (auto& val : data) {
            if (val < 0.0f) val = 0.0f;
        }
    }

    // MaxPooling 
    static void maxpool2d(const vector<float>& input, int H, int W, int channels,
                         const PoolLayer& layer, vector<float>& output,
                         vector<int>& argmax_mask, int& out_H, int& out_W, bool useDevice=false) {
        if(!useDevice) {
            int pool_size = layer.pool_size;
            int stride = layer.stride;

            out_H = (H - pool_size) / stride + 1;
            out_W = (W - pool_size) / stride + 1;

            output.assign(out_H * out_W * channels, 0.0f);
            argmax_mask.assign(out_H * out_W * channels, -1);

            for (int c = 0; c < channels; c++) {
                for (int oh = 0; oh < out_H; oh++) {
                    for (int ow = 0; ow < out_W; ow++) {
                        float max_val = -1e9f;
                        int best_idx = -1;

                        for (int ph = 0; ph < pool_size; ph++) {
                            for (int pw = 0; pw < pool_size; pw++) {
                                int ih = oh * stride + ph;
                                int iw = ow * stride + pw;

                                if (ih < H && iw < W) {
                                    int input_idx = (ih * W + iw) * channels + c;
                                    float v = input[input_idx];
                                    if (v > max_val) {
                                        max_val = v;
                                        best_idx = input_idx;
                                    }
                                }
                            }
                        }

                        int output_idx = (oh * out_W + ow) * channels + c;
                        output[output_idx] = max_val;
                        argmax_mask[output_idx] = best_idx;
                    }
                }
            }
        }
    }

    // MaxPooling backward
    static void maxpool2d_backward(const vector<int>& argmax_mask, int H, int W, int channels,
                                   const vector<float>& grad_output, vector<float>& grad_input, bool useDevice=false) {
        if (!useDevice) {
            grad_input.assign(H * W * channels, 0.0f);

            for (size_t idx = 0; idx < grad_output.size(); ++idx) {
                int input_idx = argmax_mask[idx];
                if (input_idx >= 0 && input_idx < (int)grad_input.size()) {
                    grad_input[input_idx] += grad_output[idx];
                }
            }
        }
    }

    // Nearest neighbor upsampling
    static void upsample2d(const vector<float>& input, int H, int W, int channels,
                          const UpsampleLayer& layer, vector<float>& output,
                          int& out_H, int& out_W, bool useDevice=false) {
        if(!useDevice) {
            int scale = layer.scale_factor;
            out_H = H * scale;
            out_W = W * scale;

            output.assign(out_H * out_W * channels, 0.0f);

            for (int c = 0; c < channels; c++) {
                for (int oh = 0; oh < out_H; oh++) {
                    for (int ow = 0; ow < out_W; ow++) {
                        int ih = oh / scale;
                        int iw = ow / scale;

                        int input_idx = (ih * W + iw) * channels + c;
                        int output_idx = (oh * out_W + ow) * channels + c;

                        output[output_idx] = input[input_idx];
                    }
                }
            }
        }
    }

    // Upsample backward
    static void upsample2d_backward(const vector<float>& grad_output, int out_H, int out_W,
                                   int channels, const UpsampleLayer& layer,
                                   vector<float>& grad_input, int in_H, int in_W, bool useDevice=false) {
        if (!useDevice) {
            int scale = layer.scale_factor;
            grad_input.assign(in_H * in_W * channels, 0.0f);

            for (int c = 0; c < channels; c++) {
                for (int oh = 0; oh < out_H; oh++) {
                    for (int ow = 0; ow < out_W; ow++) {
                        int ih = oh / scale;
                        int iw = ow / scale;

                        int input_idx = (ih * in_W + iw) * channels + c;
                        int output_idx = (oh * out_W + ow) * channels + c;

                        grad_input[input_idx] += grad_output[output_idx];
                    }
                }
            }
        }
    }

    // MSE Loss
    static float mse_loss(const vector<float>& pred, const vector<float>& target, bool useDevice=false) {
        if (!useDevice) {
            float sum = 0.0f;
            size_t n = pred.size();
            for (size_t i = 0; i < n; i++) {
                float diff = pred[i] - target[i];
                sum += diff * diff;
            }
            return sum / static_cast<float>(n);
        }
        else {
            return 0.0f;
        }
    }

    // MSE Loss gradient
    static void mse_loss_backward(const vector<float>& pred, const vector<float>& target,
                                 vector<float>& grad, bool useDevice=false) {
        if (!useDevice) {
            size_t n = pred.size();
            grad.resize(n);
            float scale = 2.0f / static_cast<float>(n);
            for (size_t i = 0; i < n; i++) {
                grad[i] = scale * (pred[i] - target[i]);
            }
        }
    }

    // ReLU backward
    static void relu_backward(const vector<float>& input, const vector<float>& grad_output,
                             vector<float>& grad_input, bool useDevice=false) {
        if (!useDevice) {
            grad_input.resize(input.size());
            for (size_t i = 0; i < input.size(); i++) {
                grad_input[i] = (input[i] > 0.0f) ? grad_output[i] : 0.0f;
            }
        }
    }

    // Convolution backward
    static void conv2d_backward(const vector<float>& input, int H, int W, int in_ch,
                               const vector<float>& grad_output, int out_H, int out_W,
                               ConvLayer& layer, vector<float>& grad_input, bool useDevice=false) {
        if (!useDevice) {
            int k = layer.kernel_size;
            int s = layer.stride;
            int p = layer.padding;
            int out_ch = layer.out_channels;

            grad_input.assign(H * W * in_ch, 0.0f);

            // Compute weight gradients
            for (int oc = 0; oc < out_ch; oc++) {
                for (int ic = 0; ic < in_ch; ic++) {
                    for (int kh = 0; kh < k; kh++) {
                        for (int kw = 0; kw < k; kw++) {
                            float grad_sum = 0.0f;

                            for (int oh = 0; oh < out_H; oh++) {
                                for (int ow = 0; ow < out_W; ow++) {
                                    int ih = oh * s + kh - p;
                                    int iw = ow * s + kw - p;

                                    if (ih >= 0 && ih < H && iw >= 0 && iw < W) {
                                        int input_idx = (ih * W + iw) * in_ch + ic;
                                        int output_idx = (oh * out_W + ow) * out_ch + oc;
                                        grad_sum += input[input_idx] * grad_output[output_idx];
                                    }
                                }
                            }

                            int weight_idx = ((oc * in_ch + ic) * k + kh) * k + kw;
                            layer.weight_grad[weight_idx] += grad_sum;
                        }
                    }
                }
            }

            // Compute bias gradients
            for (int oc = 0; oc < out_ch; oc++) {
                float grad_sum = 0.0f;
                for (int oh = 0; oh < out_H; oh++) {
                    for (int ow = 0; ow < out_W; ow++) {
                        int output_idx = (oh * out_W + ow) * out_ch + oc;
                        grad_sum += grad_output[output_idx];
                    }
                }
                layer.bias_grad[oc] += grad_sum;
            }

            // Compute input gradients
            for (int ih = 0; ih < H; ih++) {
                for (int iw = 0; iw < W; iw++) {
                    for (int ic = 0; ic < in_ch; ic++) {
                        float grad_sum = 0.0f;

                        for (int oc = 0; oc < out_ch; oc++) {
                            for (int kh = 0; kh < k; kh++) {
                                for (int kw = 0; kw < k; kw++) {
                                    int oh = (ih + p - kh) / s;
                                    int ow = (iw + p - kw) / s;

                                    if (oh >= 0 && oh < out_H && ow >= 0 && ow < out_W) {
                                        if ((ih + p - kh) % s == 0 && (iw + p - kw) % s == 0) {
                                            int output_idx = (oh * out_W + ow) * out_ch + oc;
                                            int weight_idx = ((oc * in_ch + ic) * k + kh) * k + kw;
                                            grad_sum += grad_output[output_idx] * layer.weights[weight_idx];
                                        }
                                    }
                                }
                            }
                        }

                        int input_idx = (ih * W + iw) * in_ch + ic;
                        grad_input[input_idx] = grad_sum;
                    }
                }
            }
        }
    }
};

// ==================== AUTOENCODER CLASS ====================

class CPUAutoencoder{
private:
    // Encoder layers
    ConvLayer conv1, conv2;
    PoolLayer pool1, pool2;

    // Decoder layers
    ConvLayer conv3, conv4, conv5;
    UpsampleLayer up1, up2;

    // Forward pass activations
    vector<float> enc1, enc1_relu, enc1_pool;
    vector<int> enc1_pool_mask;
    vector<float> enc2, enc2_relu, latent;
    vector<int> enc2_pool_mask;
    vector<float> dec1, dec1_relu, dec1_up;
    vector<float> dec2, dec2_relu, dec2_up;
    vector<float> output;

    int conv1_h, conv1_w;
    int p1_h, p1_w;
    int conv2_h, conv2_w;
    int latent_h, latent_w;
    int conv3_h, conv3_w;
    int u1_h, u1_w;
    int conv4_h, conv4_w;
    int u2_h, u2_w;
    int out_h, out_w;

    void initWeights(ConvLayer& layer) {
        random_device rd;
        mt19937 gen(rd());
        
        // He initialization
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

public:
    CPUAutoencoder() {
        // Encoder 
        conv1 = {3, 256, 3, 1, 1};    
        pool1 = {2, 2};                
        conv2 = {256, 128, 3, 1, 1};   
        pool2 = {2, 2};                

        // Decoder 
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

        cout << "Autoencoder initialized" << endl;
        cout << "Total parameters: " << getTotalParams() << endl;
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
        // Encoder 
        NeuralOps::conv2d(input, 32, 32, 3, conv1, enc1, conv1_h, conv1_w);
        enc1_relu = enc1;
        NeuralOps::relu(enc1_relu);

        NeuralOps::maxpool2d(enc1_relu, conv1_h, conv1_w, conv1.out_channels,
                            pool1, enc1_pool, enc1_pool_mask, p1_h, p1_w);

        NeuralOps::conv2d(enc1_pool, p1_h, p1_w, conv1.out_channels, conv2, enc2, conv2_h, conv2_w);
        enc2_relu = enc2;
        NeuralOps::relu(enc2_relu);

        NeuralOps::maxpool2d(enc2_relu, conv2_h, conv2_w, conv2.out_channels,
                            pool2, latent, enc2_pool_mask, latent_h, latent_w);

        // Decoder 
        NeuralOps::conv2d(latent, latent_h, latent_w, conv2.out_channels, conv3, dec1, conv3_h, conv3_w);
        dec1_relu = dec1;
        NeuralOps::relu(dec1_relu);

        NeuralOps::upsample2d(dec1_relu, conv3_h, conv3_w, conv3.out_channels, up1, dec1_up, u1_h, u1_w);

        NeuralOps::conv2d(dec1_up, u1_h, u1_w, conv3.out_channels, conv4, dec2, conv4_h, conv4_w);
        dec2_relu = dec2;
        NeuralOps::relu(dec2_relu);

        NeuralOps::upsample2d(dec2_relu, conv4_h, conv4_w, conv4.out_channels, up2, dec2_up, u2_h, u2_w);

        NeuralOps::conv2d(dec2_up, u2_h, u2_w, conv4.out_channels, conv5, output, out_h, out_w);

        return output;
    }

    vector<float> extractFeatures(const vector<float>& input) {
        // Encoder only
        NeuralOps::conv2d(input, 32, 32, 3, conv1, enc1, conv1_h, conv1_w);
        enc1_relu = enc1;
        NeuralOps::relu(enc1_relu);

        NeuralOps::maxpool2d(enc1_relu, conv1_h, conv1_w, conv1.out_channels,
                            pool1, enc1_pool, enc1_pool_mask, p1_h, p1_w);

        NeuralOps::conv2d(enc1_pool, p1_h, p1_w, conv1.out_channels, conv2, enc2, conv2_h, conv2_w);
        enc2_relu = enc2;
        NeuralOps::relu(enc2_relu);

        NeuralOps::maxpool2d(enc2_relu, conv2_h, conv2_w, conv2.out_channels,
                            pool2, latent, enc2_pool_mask, latent_h, latent_w);

        return latent; 
    }

    void backward(const vector<float>& input, const vector<float>& target) {
        // Compute loss gradient
        vector<float> grad_output;
        NeuralOps::mse_loss_backward(output, target, grad_output);

        // Backward decoder
        vector<float> grad_dec2_up;
        NeuralOps::conv2d_backward(dec2_up, u2_h, u2_w, conv4.out_channels, 
                                  grad_output, out_h, out_w, conv5, grad_dec2_up);

        vector<float> grad_dec2_relu;
        NeuralOps::upsample2d_backward(grad_dec2_up, u2_h, u2_w, conv4.out_channels, 
                                      up2, grad_dec2_relu, conv4_h, conv4_w);

        vector<float> grad_dec2;
        NeuralOps::relu_backward(dec2, grad_dec2_relu, grad_dec2);

        vector<float> grad_dec1_up;
        NeuralOps::conv2d_backward(dec1_up, u1_h, u1_w, conv3.out_channels, 
                                  grad_dec2, conv4_h, conv4_w, conv4, grad_dec1_up);

        vector<float> grad_dec1_relu;
        NeuralOps::upsample2d_backward(grad_dec1_up, u1_h, u1_w, conv3.out_channels, 
                                      up1, grad_dec1_relu, conv3_h, conv3_w);

        vector<float> grad_dec1;
        NeuralOps::relu_backward(dec1, grad_dec1_relu, grad_dec1);

        vector<float> grad_latent;
        NeuralOps::conv2d_backward(latent, latent_h, latent_w, conv2.out_channels, 
                                  grad_dec1, conv3_h, conv3_w, conv3, grad_latent);

        // Backward encoder
        vector<float> grad_enc2_relu;
        NeuralOps::maxpool2d_backward(enc2_pool_mask, conv2_h, conv2_w, conv2.out_channels,
                                     grad_latent, grad_enc2_relu);

        vector<float> grad_enc2;
        NeuralOps::relu_backward(enc2, grad_enc2_relu, grad_enc2);

        vector<float> grad_enc1_pool;
        NeuralOps::conv2d_backward(enc1_pool, p1_h, p1_w, conv1.out_channels, 
                                  grad_enc2, conv2_h, conv2_w, conv2, grad_enc1_pool);

        vector<float> grad_enc1_relu;
        NeuralOps::maxpool2d_backward(enc1_pool_mask, conv1_h, conv1_w, conv1.out_channels,
                                     grad_enc1_pool, grad_enc1_relu);

        vector<float> grad_enc1;
        NeuralOps::relu_backward(enc1, grad_enc1_relu, grad_enc1);

        vector<float> grad_input_dummy;
        NeuralOps::conv2d_backward(input, 32, 32, 3, grad_enc1, conv1_h, conv1_w, 
                                  conv1, grad_input_dummy);
    }

    void updateWeights(float learning_rate, int batch_size) {
        auto update_layer = [&](ConvLayer& layer) {
            float scale = learning_rate / static_cast<float>(batch_size);

            for (size_t i = 0; i < layer.weights.size(); i++) {
                layer.weights[i] -= scale * layer.weight_grad[i];
                layer.weight_grad[i] = 0.0f;
            }

            for (size_t i = 0; i < layer.bias.size(); i++) {
                layer.bias[i] -= scale * layer.bias_grad[i];
                layer.bias_grad[i] = 0.0f;
            }
        };

        update_layer(conv1);
        update_layer(conv2);
        update_layer(conv3);
        update_layer(conv4);
        update_layer(conv5);
    }

    void train(const vector<Image>& images, int epochs, int batch_size, float learning_rate) {
        cout << "\n=== Training Autoencoder ===" << endl;
        cout << "Epochs: " << epochs << ", Batch size: " << batch_size 
             << ", Learning rate: " << learning_rate << endl;

        for (int epoch = 0; epoch < epochs; epoch++) {
            auto epoch_start = chrono::high_resolution_clock::now();

            float total_loss = 0.0f;
            int num_batches = 0;

            for (size_t i = 0; i < images.size(); i += batch_size) {
                size_t batch_end = min(i + batch_size, images.size());
                int current_batch_size = static_cast<int>(batch_end - i);

                for (size_t j = i; j < batch_end; j++) {
                    vector<float> reconstructed = forward(images[j].data);
                    float loss = NeuralOps::mse_loss(reconstructed, images[j].data);
                    total_loss += loss;
                    backward(images[j].data, images[j].data);
                }

                updateWeights(learning_rate, current_batch_size);
                num_batches++;

                if (num_batches % 100 == 0) {
                    float avg_batch_loss = total_loss / (num_batches * batch_size);
                    cout << "  Batch " << num_batches << "/" << (images.size() / batch_size)
                         << " - Avg Loss: " << avg_batch_loss << endl;
                }
            }

            auto epoch_end = chrono::high_resolution_clock::now();
            auto duration = chrono::duration_cast<chrono::seconds>(epoch_end - epoch_start);

            float avg_loss = total_loss / static_cast<float>(images.size());
            cout << "Epoch " << (epoch + 1) << "/" << epochs
                 << " - Loss: " << avg_loss
                 << " - Time: " << duration.count() << "s" << endl;
        }
    }

    // ==================== SAVE/LOAD WEIGHTS ====================

bool saveWeights(const string& filename) {
    ofstream file(filename, ios::binary);
    if (!file) {
        cerr << "Failed to open file for writing: " << filename << endl;
        return false;
    }

    cout << "\nSaving model weights to: " << filename << endl;

    auto saveLayer = [&](const ConvLayer& layer, const string& layer_name) {
        // Save layer metadata
        file.write((char*)&layer.in_channels, sizeof(int));
        file.write((char*)&layer.out_channels, sizeof(int));
        file.write((char*)&layer.kernel_size, sizeof(int));
        file.write((char*)&layer.stride, sizeof(int));
        file.write((char*)&layer.padding, sizeof(int));
        
        // Save weights
        int wsize = layer.weights.size();
        file.write((char*)&wsize, sizeof(int));
        file.write((char*)layer.weights.data(), wsize * sizeof(float));
        
        // Save biases
        int bsize = layer.bias.size();
        file.write((char*)&bsize, sizeof(int));
        file.write((char*)layer.bias.data(), bsize * sizeof(float));
        
        cout << "  - " << layer_name << ": " << wsize << " weights, " 
             << bsize << " biases" << endl;
    };

    saveLayer(conv1, "Conv1");
    saveLayer(conv2, "Conv2");
    saveLayer(conv3, "Conv3");
    saveLayer(conv4, "Conv4");
    saveLayer(conv5, "Conv5");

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

    auto loadLayer = [&](ConvLayer& layer, const string& layer_name) {
        // Load and verify layer metadata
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
        
        // Load weights
        int wsize;
        file.read((char*)&wsize, sizeof(int));
        layer.weights.resize(wsize);
        file.read((char*)layer.weights.data(), wsize * sizeof(float));
        
        // Load biases
        int bsize;
        file.read((char*)&bsize, sizeof(int));
        layer.bias.resize(bsize);
        file.read((char*)layer.bias.data(), bsize * sizeof(float));
        
        // Reset gradients
        layer.weight_grad.assign(wsize, 0.0f);
        layer.bias_grad.assign(bsize, 0.0f);
        
        cout << "  - " << layer_name << ": " << wsize << " weights, " 
             << bsize << " biases loaded" << endl;
        return true;
    };

    if (!loadLayer(conv1, "Conv1")) { file.close(); return false; }
    if (!loadLayer(conv2, "Conv2")) { file.close(); return false; }
    if (!loadLayer(conv3, "Conv3")) { file.close(); return false; }
    if (!loadLayer(conv4, "Conv4")) { file.close(); return false; }
    if (!loadLayer(conv5, "Conv5")) { file.close(); return false; }

    file.close();
    cout << "Weights loaded successfully!" << endl;
    return true;
}

// Save features to binary file
bool saveFeatures(const string& filename,
                 const vector<vector<float>>& train_features,
                 const vector<int>& train_labels,
                 const vector<vector<float>>& test_features,
                 const vector<int>& test_labels) {
    
    ofstream file(filename, ios::binary);
    if (!file) {
        cerr << "Failed to save features to: " << filename << endl;
        return false;
    }

    cout << "\nSaving features to: " << filename << endl;

    // Save training features
    int num_train = (int)train_features.size();
    file.write((char*)&num_train, sizeof(int));
    
    for (size_t i = 0; i < train_features.size(); i++) {
        int label = train_labels[i];
        file.write((char*)&label, sizeof(int));
        
        int feature_size = (int)train_features[i].size();
        file.write((char*)&feature_size, sizeof(int));
        file.write((char*)train_features[i].data(), feature_size * sizeof(float));
    }
    
    // Save test features
    int num_test = (int)test_features.size();
    file.write((char*)&num_test, sizeof(int));
    
    for (size_t i = 0; i < test_features.size(); i++) {
        int label = test_labels[i];
        file.write((char*)&label, sizeof(int));
        
        int feature_size = (int)test_features[i].size();
        file.write((char*)&feature_size, sizeof(int));
        file.write((char*)test_features[i].data(), feature_size * sizeof(float));
    }
    
    file.close();
    cout << "Features saved: " << num_train << " train, " 
         << num_test << " test samples" << endl;
    return true;
    }
};

// ==================== MAIN ====================

void printUsage(const char* program_name) {
    cout << "\nUsage:" << endl;
    cout << "  " << program_name << " <mode> <dataset_path> <weights_path>" << endl;
    cout << "\nModes:" << endl;
    cout << "  train    - Train autoencoder and save weights" << endl;
    cout << "  extract  - Load weights and extract features" << endl;
    cout << "  test     - Load weights and test reconstruction" << endl;
    cout << "\nExamples:" << endl;
    cout << "  " << program_name << " train ./cifar-10-batches-bin ./autoencoder_weights.bin" << endl;
    cout << "  " << program_name << " extract ./cifar-10-batches-bin ./autoencoder_weights.bin" << endl;
    cout << "  " << program_name << " test ./cifar-10-batches-bin ./autoencoder_weights.bin" << endl;
    cout << endl;
}

int main(int argc, char* argv[]) {
    cout << "CIFAR-10 Convolutional Autoencoder" << endl;
    cout << "===================================" << endl;

    // Check arguments
    if (argc != 4) {
        cerr << "ERROR: Invalid number of arguments!" << endl;
        printUsage(argv[0]);
        return 1;
    }

    string mode = argv[1];
    string dataset_path = argv[2];
    string weights_path = argv[3];

    // Validate mode
    if (mode != "train" && mode != "extract" && mode != "test") {
        cerr << "ERROR: Invalid mode '" << mode << "'" << endl;
        printUsage(argv[0]);
        return 1;
    }

    // Load dataset
    CIFAR10Dataset dataset;
    if (!dataset.loadDataset(dataset_path)) {
        cerr << "Failed to load dataset from: " << dataset_path << endl;
        return 1;
    }

    const auto& train_images = dataset.getTrainImages();
    const auto& test_images = dataset.getTestImages();

    // Create autoencoder
    CPUAutoencoder autoencoder;

    // Execute based on mode
    if (mode == "train") {
        cout << "\n=== MODE: TRAINING ===" << endl;
        
        autoencoder.train(train_images, 2, 32, 0.001f);
        
        if (!autoencoder.saveWeights(weights_path)) {
            cerr << "Failed to save weights!" << endl;
            return 1;
        }
        
        cout << "\nTraining completed!" << endl;
    }
    else if (mode == "extract") {
        cout << "\n=== MODE: FEATURE EXTRACTION ===" << endl;
        
        if (!autoencoder.loadWeights(weights_path)) {
            cerr << "Failed to load weights!" << endl;
            return 1;
        }
        
        cout << "\nExtracting features..." << endl;
        auto start = chrono::high_resolution_clock::now();
        
        vector<vector<float>> train_features;
        vector<int> train_labels;
        
        cout << "Processing training images..." << endl;
        for (size_t i = 0; i < train_images.size(); i++) {
            vector<float> features = autoencoder.extractFeatures(train_images[i].data);
            train_features.push_back(features);
            train_labels.push_back(train_images[i].label);
            
            if ((i + 1) % 5000 == 0) {
                cout << "  " << (i + 1) << "/" << train_images.size() << endl;
            }
        }
        
        vector<vector<float>> test_features;
        vector<int> test_labels;
        
        cout << "Processing test images..." << endl;
        for (size_t i = 0; i < test_images.size(); i++) {
            vector<float> features = autoencoder.extractFeatures(test_images[i].data);
            test_features.push_back(features);
            test_labels.push_back(test_images[i].label);
            
            if ((i + 1) % 1000 == 0) {
                cout << "  " << (i + 1) << "/" << test_images.size() << endl;
            }
        }
        
        auto end = chrono::high_resolution_clock::now();
        auto duration = chrono::duration_cast<chrono::seconds>(end - start);
        
        cout << "\nFeature extraction completed in " << duration.count() << "s" << endl;
        
        string feature_file = "cifar10_features.bin";
        if (!autoencoder.saveFeatures(feature_file, train_features, train_labels,
                                     test_features, test_labels)) {
            return 1;
        }
    }
    else if (mode == "test") {
        cout << "\n=== MODE: RECONSTRUCTION TEST ===" << endl;
        
        if (!autoencoder.loadWeights(weights_path)) {
            return 1;
        }
        
        float total_loss = 0.0f;
        int num_samples = min(100, (int)test_images.size());
        
        for (int i = 0; i < num_samples; i++) {
            vector<float> reconstructed = autoencoder.forward(test_images[i].data);
            float loss = NeuralOps::mse_loss(reconstructed, test_images[i].data);
            total_loss += loss;
        }
        
        float avg_loss = total_loss / num_samples;
        cout << "\nAverage reconstruction loss: " << avg_loss << endl;
    }

    return 0;
}

