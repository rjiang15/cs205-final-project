#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <cuda_runtime.h>

#define CUDA_CHECK(call) do {                                       \
    cudaError_t err = (call);                                       \
    if (err != cudaSuccess) {                                       \
        std::cerr << "CUDA error: " << cudaGetErrorString(err)     \
                  << " at " << __FILE__ << ":" << __LINE__ << "\n";\
        std::exit(1);                                               \
    }                                                               \
} while (0)

#define BLOCK_SIZE 16
// Max kernel size we support is 5x5 = 25 weights
#define MAX_KERNEL_WEIGHTS 25

__constant__ float d_kernel[MAX_KERNEL_WEIGHTS];

struct Image {
    int width = 0;
    int height = 0;
    std::vector<float> pixels;

    Image() = default;
    Image(int h, int w) : width(w), height(h), pixels(static_cast<size_t>(h) * w, 0.0f) {}
};

struct Kernel {
    std::string name;
    int size = 0;
    std::vector<float> weights;
};

struct Options {
    std::string mode;
    std::string input_path;
    std::string output_path;
    std::string filter = "gaussian5";
    int width = 0;
    int height = 0;
    int iterations = 5;
    bool check = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

std::string usage() {
    std::ostringstream oss;
    oss << "Usage:\n"
        << "  ./convolution_cuda --mode synthetic --width W --height H --filter FILTER --iterations N [--check]\n\n"
        << "Supported filters: box3, gaussian3, gaussian5, sharpen3, edge3\n";
    return oss.str();
}

Options parse_args(int argc, char* argv[]) {
    if (argc == 1) fail(usage());

    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        auto need_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) fail("Missing value for " + flag);
            return argv[++i];
        };
        if (arg == "--help" || arg == "-h") {
            fail(usage());
        } else if (arg == "--mode") {
            opts.mode = need_value(arg);
        } else if (arg == "--input") {
            opts.input_path = need_value(arg);
        } else if (arg == "--write") {
            opts.output_path = need_value(arg);
        } else if (arg == "--filter") {
            opts.filter = need_value(arg);
        } else if (arg == "--width") {
            opts.width = std::stoi(need_value(arg));
        } else if (arg == "--height") {
            opts.height = std::stoi(need_value(arg));
        } else if (arg == "--iterations") {
            opts.iterations = std::stoi(need_value(arg));
        } else if (arg == "--check") {
            opts.check = true;
        } else {
            fail("Unknown argument: " + arg);
        }
    }

    if (opts.mode != "synthetic" && opts.mode != "file") fail("--mode must be 'synthetic' or 'file'");
    if (opts.iterations <= 0) fail("--iterations must be positive");
    if (opts.mode == "synthetic" && (opts.width <= 0 || opts.height <= 0))
        fail("Synthetic mode requires positive --width and --height");
    if (opts.mode == "file" && opts.input_path.empty()) fail("File mode requires --input");
    return opts;
}

std::string read_token(std::istream& in) {
    std::string token;
    while (true) {
        if (!(in >> token)) fail("Unexpected end of file while reading PGM");
        if (!token.empty() && token[0] == '#') { std::string r; std::getline(in, r); continue; }
        return token;
    }
}

Image read_pgm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) fail("Could not open input image: " + path);
    const std::string magic = read_token(in);
    if (magic != "P2" && magic != "P5") fail("Unsupported PGM format: " + magic);
    const int width = std::stoi(read_token(in));
    const int height = std::stoi(read_token(in));
    const int max_value = std::stoi(read_token(in));
    if (width <= 0 || height <= 0) fail("Invalid image dimensions");
    if (max_value <= 0 || max_value > 255) fail("Only 8-bit PGM supported");
    Image image(height, width);
    if (magic == "P2") {
        for (int i = 0; i < width * height; ++i)
            image.pixels[static_cast<size_t>(i)] = static_cast<float>(std::stoi(read_token(in)));
    } else {
        char sep = '\0'; in.get(sep);
        std::vector<unsigned char> buf(static_cast<size_t>(width) * height);
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        for (size_t i = 0; i < buf.size(); ++i) image.pixels[i] = static_cast<float>(buf[i]);
    }
    return image;
}

void write_pgm(const Image& image, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) fail("Could not open output image: " + path);
    out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
    std::vector<unsigned char> buf(image.pixels.size());
    for (size_t i = 0; i < image.pixels.size(); ++i)
        buf[i] = static_cast<unsigned char>(std::lround(std::clamp(image.pixels[i], 0.0f, 255.0f)));
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

Image make_synthetic_image(int width, int height) {
    Image image(height, width);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x) {
            const unsigned v = static_cast<unsigned>((13*x + 17*y + ((x*31)^(y*17))) & 255);
            image.pixels[static_cast<size_t>(y) * width + x] = static_cast<float>(v);
        }
    return image;
}

Kernel make_kernel(const std::string& name) {
    if (name == "box3") return {name, 3, {
        1.f/9,1.f/9,1.f/9, 1.f/9,1.f/9,1.f/9, 1.f/9,1.f/9,1.f/9}};
    if (name == "gaussian3") return {name, 3, {
        1.f/16,2.f/16,1.f/16, 2.f/16,4.f/16,2.f/16, 1.f/16,2.f/16,1.f/16}};
    if (name == "gaussian5") return {name, 5, {
        1.f/273, 4.f/273, 7.f/273, 4.f/273,1.f/273,
        4.f/273,16.f/273,26.f/273,16.f/273,4.f/273,
        7.f/273,26.f/273,41.f/273,26.f/273,7.f/273,
        4.f/273,16.f/273,26.f/273,16.f/273,4.f/273,
        1.f/273, 4.f/273, 7.f/273, 4.f/273,1.f/273}};
    if (name == "sharpen3") return {name, 3, {
        0.f,-1.f,0.f, -1.f,5.f,-1.f, 0.f,-1.f,0.f}};
    if (name == "edge3") return {name, 3, {
        0.f,-1.f,0.f, -1.f,4.f,-1.f, 0.f,-1.f,0.f}};
    fail("Unknown filter: " + name);
}

// CPU reference for correctness check
void convolve_cpu(const Image& input, Image& output, const Kernel& kernel) {
    const int W = input.width, H = input.height;
    const int ksize = kernel.size, radius = ksize / 2;
    for (int y = 0; y < H; ++y)
        for (int x = 0; x < W; ++x) {
            float sum = 0.f;
            for (int ky = 0; ky < ksize; ++ky) {
                const int iy = y + ky - radius;
                if (iy < 0 || iy >= H) continue;
                for (int kx = 0; kx < ksize; ++kx) {
                    const int ix = x + kx - radius;
                    if (ix < 0 || ix >= W) continue;
                    sum += input.pixels[static_cast<size_t>(iy)*W+ix] *
                           kernel.weights[static_cast<size_t>(ky*ksize+kx)];
                }
            }
            output.pixels[static_cast<size_t>(y)*W+x] = sum;
        }
}

// Each thread computes one output pixel. Kernel weights are in constant memory.
__global__ void convolve_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    int width, int height, int ksize)
{
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const int radius = ksize / 2;
    float sum = 0.f;

    for (int ky = 0; ky < ksize; ++ky) {
        const int iy = y + ky - radius;
        if (iy < 0 || iy >= height) continue;
        for (int kx = 0; kx < ksize; ++kx) {
            const int ix = x + kx - radius;
            if (ix < 0 || ix >= width) continue;
            sum += input[iy * width + ix] * d_kernel[ky * ksize + kx];
        }
    }

    output[y * width + x] = sum;
}

double checksum(const Image& image) {
    return std::accumulate(image.pixels.begin(), image.pixels.end(), 0.0);
}

int main(int argc, char* argv[]) {
    try {
        const Options opts = parse_args(argc, argv);
        const Kernel kernel = make_kernel(opts.filter);

        if (static_cast<int>(kernel.weights.size()) > MAX_KERNEL_WEIGHTS) {
            fail("Kernel has more than " + std::to_string(MAX_KERNEL_WEIGHTS) + " weights");
        }

        Image input;
        if (opts.mode == "synthetic") {
            input = make_synthetic_image(opts.width, opts.height);
        } else {
            input = read_pgm(opts.input_path);
        }

        const int W = input.width;
        const int H = input.height;
        const size_t n_pixels = static_cast<size_t>(W) * H;

        // Upload kernel weights to constant memory
        CUDA_CHECK(cudaMemcpyToSymbol(d_kernel, kernel.weights.data(),
                                      kernel.weights.size() * sizeof(float)));

        // Allocate device memory
        float *d_input, *d_output;
        CUDA_CHECK(cudaMalloc(&d_input,  n_pixels * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_output, n_pixels * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(d_input, input.pixels.data(), n_pixels * sizeof(float), cudaMemcpyHostToDevice));

        const dim3 block(BLOCK_SIZE, BLOCK_SIZE);
        const dim3 grid((W + BLOCK_SIZE - 1) / BLOCK_SIZE, (H + BLOCK_SIZE - 1) / BLOCK_SIZE);

        // Correctness check
        if (opts.check) {
            Image cpu_out(H, W);
            convolve_cpu(input, cpu_out, kernel);

            convolve_kernel<<<grid, block>>>(d_input, d_output, W, H, kernel.size);
            CUDA_CHECK(cudaDeviceSynchronize());

            Image gpu_out(H, W);
            CUDA_CHECK(cudaMemcpy(gpu_out.pixels.data(), d_output, n_pixels * sizeof(float), cudaMemcpyDeviceToHost));

            float max_diff = 0.f;
            for (size_t i = 0; i < n_pixels; ++i)
                max_diff = std::max(max_diff, std::fabs(gpu_out.pixels[i] - cpu_out.pixels[i]));
            std::cout << "verification_max_abs_diff: " << max_diff << "\n";
        }

        // Warm-up
        convolve_kernel<<<grid, block>>>(d_input, d_output, W, H, kernel.size);
        CUDA_CHECK(cudaDeviceSynchronize());

        // Timed iterations using CUDA events
        cudaEvent_t ev_start, ev_stop;
        CUDA_CHECK(cudaEventCreate(&ev_start));
        CUDA_CHECK(cudaEventCreate(&ev_stop));

        CUDA_CHECK(cudaEventRecord(ev_start));
        for (int iter = 0; iter < opts.iterations; ++iter) {
            convolve_kernel<<<grid, block>>>(d_input, d_output, W, H, kernel.size);
        }
        CUDA_CHECK(cudaEventRecord(ev_stop));
        CUDA_CHECK(cudaEventSynchronize(ev_stop));

        float elapsed_ms = 0.f;
        CUDA_CHECK(cudaEventElapsedTime(&elapsed_ms, ev_start, ev_stop));
        const double avg_ms = static_cast<double>(elapsed_ms) / opts.iterations;

        // Copy result back
        Image output(H, W);
        CUDA_CHECK(cudaMemcpy(output.pixels.data(), d_output, n_pixels * sizeof(float), cudaMemcpyDeviceToHost));

        if (!opts.output_path.empty()) write_pgm(output, opts.output_path);

        CUDA_CHECK(cudaFree(d_input));
        CUDA_CHECK(cudaFree(d_output));
        CUDA_CHECK(cudaEventDestroy(ev_start));
        CUDA_CHECK(cudaEventDestroy(ev_stop));

        const double sum = checksum(output);

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "mode: " << opts.mode << "\n";
        std::cout << "image_width: " << W << "\n";
        std::cout << "image_height: " << H << "\n";
        std::cout << "filter: " << kernel.name << "\n";
        std::cout << "kernel_size: " << kernel.size << "\n";
        std::cout << "iterations: " << opts.iterations << "\n";
        std::cout << "block_size: " << BLOCK_SIZE << "x" << BLOCK_SIZE << "\n";
        std::cout << "average_time_ms: " << avg_ms << "\n";
        std::cout << "checksum: " << sum << "\n";
        std::cout << "CSV," << W << ',' << H << ','
                  << kernel.name << ',' << opts.iterations << ',' << avg_ms << ',' << sum << "\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
