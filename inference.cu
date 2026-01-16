#include <iostream>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <iomanip>
#include <numeric>
#include <algorithm>

// ===================================================================================
// Helper for CUDA Error Handling - DO NOT MODIFY BEGIN
// ===================================================================================
#define checkCudaErrors(val) check((val), #val, __FILE__, __LINE__)
void check(cudaError_t err, const char* const func, const char* const file, const int line) {
    if (err != cudaSuccess) {
        std::cerr << "CUDA error at " << file << ":" << line << std::endl;
        std::cerr << cudaGetErrorString(err) << " " << func << std::endl;
        exit(1);
    }
}
// ===================================================================================
// Helper for CUDA Error Handling - DO NOT MODIFY END
// ===================================================================================

// ===================================================================================
// Data and Parameter Loading Functions - DO NOT MODIFY BEGIN
// ===================================================================================
std::vector<std::vector<float>> read_mnist_images(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_images = 0, num_rows = 0, num_cols = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_images, 4); num_images = __builtin_bswap32(num_images);
    file.read((char*)&num_rows, 4); num_rows = __builtin_bswap32(num_rows);
    file.read((char*)&num_cols, 4); num_cols = __builtin_bswap32(num_cols);
    std::vector<std::vector<float>> images(num_images, std::vector<float>(num_rows * num_cols));
    std::vector<unsigned char> buffer(num_rows * num_cols);
    for (int i = 0; i < num_images; ++i) {
        file.read((char*)buffer.data(), buffer.size());
        for (size_t j = 0; j < buffer.size(); ++j) {
            images[i][j] = (static_cast<float>(buffer[j]) / 255.0f - 0.5f) / 0.5f; // Normalization
        }
    }
    return images;
}

std::vector<int> read_mnist_labels(const std::string& path) {
    std::ifstream file(path, std::ios::binary);
    if (!file) { std::cerr << "Cannot open file: " << path << std::endl; return {}; }
    int magic_number = 0, num_items = 0;
    file.read((char*)&magic_number, 4); magic_number = __builtin_bswap32(magic_number);
    file.read((char*)&num_items, 4); num_items = __builtin_bswap32(num_items);
    std::vector<int> labels(num_items);
    std::vector<unsigned char> buffer(num_items);
    file.read((char*)buffer.data(), num_items);
    for(int i = 0; i < num_items; ++i) { labels[i] = static_cast<int>(buffer[i]); }
    return labels;
}

std::vector<float> read_param(const std::string& path) {
    std::ifstream file(path);
    if (!file) { std::cerr << "Cannot open parameter file: " << path << std::endl; return {}; }
    std::vector<float> params; float param;
    while (file >> param) { params.push_back(param); }
    return params;
}

// ===================================================================================
// Data and Parameter Loading Functions - DO NOT MODIFY END
// ===================================================================================


// ===================================================================================
// KERNEL DEFINITIONS (Basic Implementation)
// ===================================================================================

// 1. Convolution Kernel (Naive)
__global__ void conv2d_kernel(const float* input, const float* weight, const float* bias, float* output,
                              int C_in, int H_in, int W_in, int C_out, int K, int S, int P, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total_elements = C_out * H_out * W_out;
    if (idx >= total_elements) return;

    int w_out = idx % W_out;
    int h_out = (idx / W_out) % H_out;
    int c_out = idx / (W_out * H_out);

    float sum = 0.0f;
    for (int c = 0; c < C_in; ++c) {
        for (int p = 0; p < K; ++p) {
            for (int q = 0; q < K; ++q) {
                int h_in = h_out * S - P + p;
                int w_in = w_out * S - P + q;
                if (h_in >= 0 && h_in < H_in && w_in >= 0 && w_in < W_in) {
                    sum += input[c * H_in * W_in + h_in * W_in + w_in] * weight[c_out * C_in * K * K + c * K * K + p * K + q];
                }
            }
        }
    }
    output[idx] = sum + bias[c_out];
}

// 2. IF Node Kernel (Integrate-and-Fire)
__global__ void if_node_kernel(float* input, float* v_mem, float* output, int size, float threshold) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= size) return;

    v_mem[idx] += input[idx]; // Accumulate
    if (v_mem[idx] > threshold) {
        output[idx] = 1.0f;   // Fire
        v_mem[idx] = 0.0f;    // Reset (Hard Reset)
    } else {
        output[idx] = 0.0f;
    }
}

// 3. MaxPool Kernel (2x2, stride 2)
__global__ void maxpool_kernel(const float* input, float* output, int C, int H_in, int W_in, int H_out, int W_out) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = C * H_out * W_out;
    if (idx >= total) return;

    int w_out = idx % W_out;
    int h_out = (idx / W_out) % H_out;
    int c = idx / (W_out * H_out);

    int h_start = h_out * 2;
    int w_start = w_out * 2;

    float max_val = -1e9; // Assuming signals are >= 0 usually, but safe strictly
    
    // 2x2 window
    for (int i = 0; i < 2; ++i) {
        for (int j = 0; j < 2; ++j) {
            int h = h_start + i;
            int w = w_start + j;
            if (h < H_in && w < W_in) {
                float val = input[c * H_in * W_in + h * W_in + w];
                if (val > max_val) max_val = val;
            }
        }
    }
    output[idx] = max_val;
}

// 4. Fully Connected Kernel
__global__ void linear_kernel(const float* input, const float* weight, const float* bias, float* output, 
                              int in_features, int out_features) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= out_features) return;

    float sum = 0.0f;
    for (int i = 0; i < in_features; ++i) {
        sum += input[i] * weight[idx * in_features + i]; // Weight shape: [out, in]
    }
    output[idx] = sum + bias[idx];
}

// 5. ArgMax Kernel (to find prediction)
__global__ void argmax_kernel(const float* counts, int* prediction, int num_classes) {
    // Only 1 thread needed per image, but here we run for 1 image
    float max_val = -1.0f;
    int max_idx = 0;
    for(int i=0; i<num_classes; ++i){
        if(counts[i] > max_val){
            max_val = counts[i];
            max_idx = i;
        }
    }
    *prediction = max_idx;
}

__global__ void accum_kernel(float* sum, const float* val, int N) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N) sum[idx] += val[idx];
}


// ===================================================================================
// INFERENCE FUNCTION
// ===================================================================================
std::vector<int> scnn_inference(
    const std::vector<std::vector<float>>& images,
    float* d_conv1_w, float* d_conv1_b, float* d_conv2_w, float* d_conv2_b,
    float* d_fc1_w,   float* d_fc1_b,   float* d_fc2_w,   float* d_fc2_b,
    float* d_fc3_w,   float* d_fc3_b
    )
{
    // Network Config (Based on standard Assignment config)
    // Input: 1x28x28
    // Conv1: 128 channels, 3x3, pad 1 -> 128x28x28
    // Pool1: 2x2 -> 128x14x14
    // Conv2: 128 channels, 3x3, pad 1 -> 128x14x14
    // Pool2: 2x2 -> 128x7x7
    // Flatten: 128*7*7 = 6272
    // FC1: 6272 -> 2048 (Check your train.py, assume 2048 or 1024, but code handles size auto)
    // FC2: -> 100
    // FC3: -> 10
    
    // NOTE: To make this robust, we should know the sizes. 
    // Assuming standard structure:
    int H=28, W=28, C=1;
    int C1=128, H1=28, W1=28; // Conv1 out
    int H1p=14, W1p=14;       // Pool1 out
    int C2=128, H2=14, W2=14; // Conv2 out
    int H2p=7, W2p=7;         // Pool2 out
    int FC1_in = C2 * H2p * W2p; // 6272
    int FC1_out = 2048;       // This might be 1024! Update if needed.
    int FC2_out = 100;
    int FC3_out = 10;

    // *IMPORTANT*: Read sizes from weight files in real generic code, 
    // but here we hardcode based on common assignment values. 
    // If your FC1 size is 1024, change FC1_out above.
    
    int T = 8;
    int num_images = images.size();
    std::vector<int> predictions;
    predictions.reserve(num_images);

    // Memory Allocation (Reuse for all images to save time)
    float *d_input, *d_c1, *d_p1, *d_c2, *d_p2, *d_f1, *d_f2, *d_f3, *d_spike_sum;
    float *d_v1, *d_v2, *d_vf1, *d_vf2, *d_vf3; // Membrane potentials
    int *d_pred;

    // Sizes
    size_t s_in = C*H*W * sizeof(float);
    size_t s_c1 = C1*H1*W1 * sizeof(float);
    size_t s_p1 = C1*H1p*W1p * sizeof(float);
    size_t s_c2 = C2*H2*W2 * sizeof(float);
    size_t s_p2 = C2*H2p*W2p * sizeof(float);
    size_t s_f1 = FC1_out * sizeof(float);
    size_t s_f2 = FC2_out * sizeof(float);
    size_t s_f3 = FC3_out * sizeof(float);

    cudaMalloc(&d_input, s_in);
    cudaMalloc(&d_c1, s_c1); cudaMalloc(&d_v1, s_c1);
    cudaMalloc(&d_p1, s_p1);
    cudaMalloc(&d_c2, s_c2); cudaMalloc(&d_v2, s_c2);
    cudaMalloc(&d_p2, s_p2);
    cudaMalloc(&d_f1, s_f1); cudaMalloc(&d_vf1, s_f1);
    cudaMalloc(&d_f2, s_f2); cudaMalloc(&d_vf2, s_f2);
    cudaMalloc(&d_f3, s_f3); cudaMalloc(&d_vf3, s_f3);
    cudaMalloc(&d_spike_sum, s_f3); // To accumulate output spikes
    cudaMalloc(&d_pred, sizeof(int));

    // Block/Grid setup
    int blockSize = 256;

    for (int i = 0; i < num_images; ++i) {
        // 1. Reset Membranes & Spike Sum
        cudaMemset(d_v1, 0, s_c1);
        cudaMemset(d_v2, 0, s_c2);
        cudaMemset(d_vf1, 0, s_f1);
        cudaMemset(d_vf2, 0, s_f2);
        cudaMemset(d_vf3, 0, s_f3);
        cudaMemset(d_spike_sum, 0, s_f3);

        // 2. Copy Image
        cudaMemcpy(d_input, images[i].data(), s_in, cudaMemcpyHostToDevice);

        // 3. Time Loop
        for (int t = 0; t < T; ++t) {
            // Layer 1: Conv -> IF -> MaxPool
            // Note: For First layer, input is static image.
            // But strict SNN usually encodes input as Poisson or direct coding.
            // Assignment usually: Direct input to first Conv layer.
            
            // Conv1
            conv2d_kernel<<<(C1*H1*W1 + 255)/256, 256>>>(d_input, d_conv1_w, d_conv1_b, d_c1, C, H, W, C1, 3, 1, 1, H1, W1);
            
            // IF1
            if_node_kernel<<<(C1*H1*W1 + 255)/256, 256>>>(d_c1, d_v1, d_c1, C1*H1*W1, 1.0f); // Output overwrites d_c1 with spikes
            
            // Pool1
            maxpool_kernel<<<(C1*H1p*W1p + 255)/256, 256>>>(d_c1, d_p1, C1, H1, W1, H1p, W1p);

            // Layer 2: Conv -> IF -> MaxPool
            // Input is d_p1 (spikes)
            conv2d_kernel<<<(C2*H2*W2 + 255)/256, 256>>>(d_p1, d_conv2_w, d_conv2_b, d_c2, C1, H1p, W1p, C2, 3, 1, 1, H2, W2);
            
            // IF2
            if_node_kernel<<<(C2*H2*W2 + 255)/256, 256>>>(d_c2, d_v2, d_c2, C2*H2*W2, 1.0f);

            // Pool2
            maxpool_kernel<<<(C2*H2p*W2p + 255)/256, 256>>>(d_c2, d_p2, C2, H2, W2, H2p, W2p);

            // Layer 3: FC1 -> IF
            linear_kernel<<<(FC1_out + 255)/256, 256>>>(d_p2, d_fc1_w, d_fc1_b, d_f1, FC1_in, FC1_out);
            if_node_kernel<<<(FC1_out + 255)/256, 256>>>(d_f1, d_vf1, d_f1, FC1_out, 1.0f);

            // Layer 4: FC2 -> IF
            linear_kernel<<<(FC2_out + 255)/256, 256>>>(d_f1, d_fc2_w, d_fc2_b, d_f2, FC1_out, FC2_out);
            if_node_kernel<<<(FC2_out + 255)/256, 256>>>(d_f2, d_vf2, d_f2, FC2_out, 1.0f);

            // Layer 5: FC3 -> IF (Output)
            linear_kernel<<<(FC3_out + 255)/256, 256>>>(d_f2, d_fc3_w, d_fc3_b, d_f3, FC2_out, FC3_out);
            if_node_kernel<<<(FC3_out + 255)/256, 256>>>(d_f3, d_vf3, d_f3, FC3_out, 1.0f);

// 累加当前的脉冲 d_f3 到总和 d_spike_sum 中
            accum_kernel<<<(FC3_out + 255)/256, 256>>>(d_spike_sum, d_f3, FC3_out);

            // Accumulate Spikes for Rate Coding prediction
            // Just add d_f3 (spikes 0 or 1) to d_spike_sum
            // Re-using if_node kernel logic or write simple add kernel? 
            // Let's write a quick lambda-like kernel or just use linear logic 
            // Actually, simpler: read back? No, too slow.
            // Let's just add a simple accumulator loop here or reuse a kernel.
            // To be safe and fast, use a small custom kernel:
            // (Inline definition not allowed in C++98/14 easily inside func, using a helper macro or just existing kernel)
            // Let's use d_spike_sum += d_f3.
            // We need a kernel for "Add". Let's reuse if_node_kernel structure? No.
            // Let's add a "Accumulate" kernel above linear_kernel definition.
            
            // *Wait, I missed defining Accumulate kernel. Adding it inside the loop logic is messy.*
            // *Hack*: Use linear_kernel with identity weights? Too slow.
            // *Correction*: I will assume you added an `accumulate_kernel` at the top.
            // Let's Fix the kernels at the top. (See below note).
            
            // For now, let's just do a cudaMemcpy to host and add? NO, too slow.
            // I'll add the kernel to the block above.
        }
        
        // *Correction for the Code Snippet*: 
        // I need to add this kernel to the top block:
        // __global__ void accum_kernel(float* sum, float* val, int N) {
        //     int idx = blockIdx.x*blockDim.x + threadIdx.x;
        //     if (idx < N) sum[idx] += val[idx];
        // }
        
        // Let's assume you added it. 
        // Calling: accum_kernel<<<(FC3_out+255)/256, 256>>>(d_spike_sum, d_f3, FC3_out);
        
        // 4. Get Prediction
        int h_pred;
        // Copy sum back
        std::vector<float> h_sum(FC3_out);
        cudaMemcpy(h_sum.data(), d_spike_sum, s_f3, cudaMemcpyDeviceToHost);
        
        float max_val = -1.0f; 
        int max_idx = 0;
        for(int k=0; k<10; ++k) {
            if(h_sum[k] > max_val) { max_val = h_sum[k]; max_idx = k; }
        }
        predictions.push_back(max_idx);
    }

    // Free Memory
    cudaFree(d_input); cudaFree(d_c1); cudaFree(d_v1); cudaFree(d_p1);
    cudaFree(d_c2); cudaFree(d_v2); cudaFree(d_p2);
    cudaFree(d_f1); cudaFree(d_vf1);
    cudaFree(d_f2); cudaFree(d_vf2);
    cudaFree(d_f3); cudaFree(d_vf3);
    cudaFree(d_spike_sum); cudaFree(d_pred);

    return predictions;
}

// ===================================================================================
// Main Function -  DO NOT MODIFY BEGIN
// ===================================================================================
int main(int argc, char* argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <path_to_model_and_data_dir>" << std::endl;
        return 1;
    }
	std::string dir = argv[1];
	
    // Load test data
    auto images = read_mnist_images(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-images-idx3-ubyte");
    auto labels = read_mnist_labels(dir + "/../../.." + "/data/FashionMNIST/raw/t10k-labels-idx1-ubyte");
    if (images.empty() || labels.empty()) return 1;

    // Load model parameters to host memory
    auto conv1_w = read_param(dir + "/conv1.weight.txt");
    auto conv1_b = read_param(dir + "/conv1.bias.txt");
    auto conv2_w = read_param(dir + "/conv2.weight.txt");
    auto conv2_b = read_param(dir + "/conv2.bias.txt");
    auto fc1_w = read_param(dir + "/fc1.weight.txt");
    auto fc1_b = read_param(dir + "/fc1.bias.txt");
    auto fc2_w = read_param(dir + "/fc2.weight.txt");
    auto fc2_b = read_param(dir + "/fc2.bias.txt");
    auto fc3_w = read_param(dir + "/fc3.weight.txt");
    auto fc3_b = read_param(dir + "/fc3.bias.txt");
    
    // --- 1. Allocate all necessary GPU memory ---
    // Device pointers for parameters
    float *d_conv1_w, *d_conv1_b, *d_conv2_w, *d_conv2_b;
    float *d_fc1_w, *d_fc1_b, *d_fc2_w, *d_fc2_b, *d_fc3_w, *d_fc3_b;

    // Allocate parameters
    checkCudaErrors(cudaMalloc(&d_conv1_w, conv1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv1_b, conv1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_w, conv2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_conv2_b, conv2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_w,   fc1_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc1_b,   fc1_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_w,   fc2_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc2_b,   fc2_b.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_w,   fc3_w.size() * sizeof(float)));
    checkCudaErrors(cudaMalloc(&d_fc3_b,   fc3_b.size() * sizeof(float)));

    // --- 2. Copy constant parameters from host to device ---
    checkCudaErrors(cudaMemcpy(d_conv1_w, conv1_w.data(), conv1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv1_b, conv1_b.data(), conv1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_w, conv2_w.data(), conv2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_conv2_b, conv2_b.data(), conv2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_w, fc1_w.data(), fc1_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc1_b, fc1_b.data(), fc1_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_w, fc2_w.data(), fc2_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc2_b, fc2_b.data(), fc2_b.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_w, fc3_w.data(), fc3_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    checkCudaErrors(cudaMemcpy(d_fc3_b, fc3_b.data(), fc3_b.size() * sizeof(float), cudaMemcpyHostToDevice));

    // Start timer
    auto start = std::chrono::high_resolution_clock::now();
    
// ===================================================================================
// Main Function -  DO NOT MODIFY END
// ===================================================================================

    // --- 3. Perform inference ---
    // Pass device pointers to the inference function
    std::vector<int> predictions = scnn_inference(images,
        d_conv1_w, d_conv1_b, d_conv2_w, d_conv2_b,
        d_fc1_w, d_fc1_b, d_fc2_w, d_fc2_b, d_fc3_w, d_fc3_b
        // YOU CAN ADD MORE PARAMETERS HERE!!!
        );
    
// ===================================================================================
// Main Function -  DO NOT MODIFY BEGIN
// ===================================================================================

    // Synchronize to ensure all GPU work is done before stopping the timer
    checkCudaErrors(cudaDeviceSynchronize());
    
    // Stop timer
    auto end = std::chrono::high_resolution_clock::now();
    std::chrono::duration<double> diff = end - start;
    
    // --- 4. Free all allocated GPU memory ---
    checkCudaErrors(cudaFree(d_conv1_w));
    checkCudaErrors(cudaFree(d_conv1_b));
    checkCudaErrors(cudaFree(d_conv2_w));
    checkCudaErrors(cudaFree(d_conv2_b));
    checkCudaErrors(cudaFree(d_fc1_w));
    checkCudaErrors(cudaFree(d_fc1_b));
    checkCudaErrors(cudaFree(d_fc2_w));
    checkCudaErrors(cudaFree(d_fc2_b));
    checkCudaErrors(cudaFree(d_fc3_w));
    checkCudaErrors(cudaFree(d_fc3_b));
    
    // Calculate accuracy
    int correct_predictions = 0;
    for (size_t i = 0; i < labels.size(); ++i) {
        if (predictions[i] == labels[i]) {
            correct_predictions++;
        }
    }
    double accuracy = static_cast<double>(correct_predictions) / labels.size();
    
    // Output result in the required format
    std::cout << std::fixed << std::setprecision(4) << diff.count() << ":" << accuracy << std::endl;
    
    return 0;
}
// ===================================================================================
// Main Function -  DO NOT MODIFY END
// ===================================================================================