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

#ifdef _OPENMP
#include <omp.h>
#endif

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
    std::string mode;           // synthetic or file
    std::string input_path;     // required in file mode
    std::string output_path;    // optional in synthetic mode, required in file mode for writing
    std::string filter = "gaussian5";
    int width = 0;              // required in synthetic mode
    int height = 0;             // required in synthetic mode
    int iterations = 5;
    bool check = false;
};

[[noreturn]] void fail(const std::string& message) {
    throw std::runtime_error(message);
}

std::string usage() {
    std::ostringstream oss;
    oss << "Usage:\n"
        << "  ./convolution_omp --mode synthetic --width W --height H --filter FILTER --iterations N [--write output.pgm] [--check]\n"
        << "  ./convolution_omp --mode file --input input.pgm --filter FILTER --iterations N [--write output.pgm] [--check]\n\n"
        << "Supported filters: box3, gaussian3, gaussian5, sharpen3, edge3\n\n"
        << "Examples:\n"
        << "  ./convolution_omp --mode synthetic --width 4096 --height 4096 --filter gaussian5 --iterations 10\n"
        << "  ./convolution_omp --mode file --input lena.pgm --write lena_blur.pgm --filter gaussian5 --iterations 1 --check\n";
    return oss.str();
}

Options parse_args(int argc, char* argv[]) {
    if (argc == 1) {
        fail(usage());
    }

    Options opts;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        auto need_value = [&](const std::string& flag) -> std::string {
            if (i + 1 >= argc) {
                fail("Missing value for " + flag + "\n\n" + usage());
            }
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
            fail("Unknown argument: " + arg + "\n\n" + usage());
        }
    }

    if (opts.mode != "synthetic" && opts.mode != "file") {
        fail("--mode must be either 'synthetic' or 'file'\n\n" + usage());
    }
    if (opts.iterations <= 0) {
        fail("--iterations must be positive");
    }
    if (opts.mode == "synthetic") {
        if (opts.width <= 0 || opts.height <= 0) {
            fail("Synthetic mode requires positive --width and --height");
        }
    }
    if (opts.mode == "file" && opts.input_path.empty()) {
        fail("File mode requires --input input.pgm");
    }

    return opts;
}

std::string read_token(std::istream& in) {
    std::string token;
    while (true) {
        if (!(in >> token)) {
            fail("Unexpected end of file while reading PGM");
        }
        if (!token.empty() && token[0] == '#') {
            std::string rest_of_line;
            std::getline(in, rest_of_line);
            continue;
        }
        return token;
    }
}

Image read_pgm(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        fail("Could not open input image: " + path);
    }

    const std::string magic = read_token(in);
    if (magic != "P2" && magic != "P5") {
        fail("Unsupported PGM format in " + path + ". Use P2 or P5.");
    }

    const int width = std::stoi(read_token(in));
    const int height = std::stoi(read_token(in));
    const int max_value = std::stoi(read_token(in));

    if (width <= 0 || height <= 0) {
        fail("Invalid image dimensions in " + path);
    }
    if (max_value <= 0 || max_value > 255) {
        fail("Only 8-bit PGM files are supported (max value <= 255)");
    }

    Image image(height, width);

    if (magic == "P2") {
        for (int i = 0; i < width * height; ++i) {
            image.pixels[static_cast<size_t>(i)] = static_cast<float>(std::stoi(read_token(in)));
        }
    } else {
        char separator = '\0';
        in.get(separator);
        if (!in || !std::isspace(static_cast<unsigned char>(separator))) {
            fail("Malformed P5 header in " + path);
        }
        std::vector<unsigned char> buffer(static_cast<size_t>(width) * height);
        in.read(reinterpret_cast<char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
        if (!in) {
            fail("Could not read pixel data from " + path);
        }
        for (size_t i = 0; i < buffer.size(); ++i) {
            image.pixels[i] = static_cast<float>(buffer[i]);
        }
    }

    return image;
}

void write_pgm(const Image& image, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        fail("Could not open output image: " + path);
    }

    out << "P5\n" << image.width << ' ' << image.height << "\n255\n";

    std::vector<unsigned char> buffer(image.pixels.size());
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        const float value = std::clamp(image.pixels[i], 0.0f, 255.0f);
        buffer[i] = static_cast<unsigned char>(std::lround(value));
    }

    out.write(reinterpret_cast<const char*>(buffer.data()), static_cast<std::streamsize>(buffer.size()));
    if (!out) {
        fail("Could not write pixel data to " + path);
    }
}

Image make_synthetic_image(int width, int height) {
    Image image(height, width);
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            const unsigned value = static_cast<unsigned>((13 * x + 17 * y + ((x * 31) ^ (y * 17))) & 255);
            image.pixels[static_cast<size_t>(y) * width + x] = static_cast<float>(value);
        }
    }
    return image;
}

Kernel make_kernel(const std::string& name) {
    if (name == "box3") {
        return {name, 3, {
            1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f,
            1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f,
            1.0f / 9.0f, 1.0f / 9.0f, 1.0f / 9.0f
        }};
    }
    if (name == "gaussian3") {
        return {name, 3, {
            1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f,
            2.0f / 16.0f, 4.0f / 16.0f, 2.0f / 16.0f,
            1.0f / 16.0f, 2.0f / 16.0f, 1.0f / 16.0f
        }};
    }
    if (name == "gaussian5") {
        return {name, 5, {
            1.0f / 273.0f,  4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f, 1.0f / 273.0f,
            4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
            7.0f / 273.0f, 26.0f / 273.0f, 41.0f / 273.0f, 26.0f / 273.0f, 7.0f / 273.0f,
            4.0f / 273.0f, 16.0f / 273.0f, 26.0f / 273.0f, 16.0f / 273.0f, 4.0f / 273.0f,
            1.0f / 273.0f,  4.0f / 273.0f,  7.0f / 273.0f,  4.0f / 273.0f, 1.0f / 273.0f
        }};
    }
    if (name == "sharpen3") {
        return {name, 3, {
             0.0f, -1.0f,  0.0f,
            -1.0f,  5.0f, -1.0f,
             0.0f, -1.0f,  0.0f
        }};
    }
    if (name == "edge3") {
        return {name, 3, {
             0.0f, -1.0f,  0.0f,
            -1.0f,  4.0f, -1.0f,
             0.0f, -1.0f,  0.0f
        }};
    }

    fail("Unknown filter: " + name + ". Supported filters: box3, gaussian3, gaussian5, sharpen3, edge3");
}

void convolve_serial(const Image& input, Image& output, const Kernel& kernel) {
    const int width = input.width;
    const int height = input.height;
    const int ksize = kernel.size;
    const int radius = ksize / 2;

    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = 0; ky < ksize; ++ky) {
                const int iy = y + ky - radius;
                if (iy < 0 || iy >= height) {
                    continue;
                }
                const int input_row = iy * width;
                const int kernel_row = ky * ksize;
                for (int kx = 0; kx < ksize; ++kx) {
                    const int ix = x + kx - radius;
                    if (ix < 0 || ix >= width) {
                        continue;
                    }
                    sum += input.pixels[static_cast<size_t>(input_row + ix)] *
                           kernel.weights[static_cast<size_t>(kernel_row + kx)];
                }
            }
            output.pixels[static_cast<size_t>(y) * width + x] = sum;
        }
    }
}

void convolve_openmp(const Image& input, Image& output, const Kernel& kernel) {
    const int width = input.width;
    const int height = input.height;
    const int ksize = kernel.size;
    const int radius = ksize / 2;

    #pragma omp parallel for schedule(static)
    for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = 0; ky < ksize; ++ky) {
                const int iy = y + ky - radius;
                if (iy < 0 || iy >= height) {
                    continue;
                }
                const int input_row = iy * width;
                const int kernel_row = ky * ksize;
                for (int kx = 0; kx < ksize; ++kx) {
                    const int ix = x + kx - radius;
                    if (ix < 0 || ix >= width) {
                        continue;
                    }
                    sum += input.pixels[static_cast<size_t>(input_row + ix)] *
                           kernel.weights[static_cast<size_t>(kernel_row + kx)];
                }
            }
            output.pixels[static_cast<size_t>(y) * width + x] = sum;
        }
    }
}

double checksum(const Image& image) {
    return std::accumulate(image.pixels.begin(), image.pixels.end(), 0.0);
}

float max_abs_diff(const Image& a, const Image& b) {
    if (a.width != b.width || a.height != b.height) {
        fail("Image size mismatch during verification");
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < a.pixels.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(a.pixels[i] - b.pixels[i]));
    }
    return max_diff;
}

int get_thread_count() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

int main(int argc, char* argv[]) {
    try {
        const Options opts = parse_args(argc, argv);
        const Kernel kernel = make_kernel(opts.filter);

        Image input;
        if (opts.mode == "synthetic") {
            input = make_synthetic_image(opts.width, opts.height);
        } else {
            input = read_pgm(opts.input_path);
        }

        Image output(input.height, input.width);

        if (opts.check) {
            Image serial_output(input.height, input.width);
            convolve_serial(input, serial_output, kernel);
            convolve_openmp(input, output, kernel);
            const float diff = max_abs_diff(serial_output, output);
            std::cout << "verification_max_abs_diff: " << diff << "\n";
        }

        // Warm-up run before timing.
        convolve_openmp(input, output, kernel);

        const auto start = std::chrono::high_resolution_clock::now();
        for (int iter = 0; iter < opts.iterations; ++iter) {
            convolve_openmp(input, output, kernel);
        }
        const auto stop = std::chrono::high_resolution_clock::now();

        const double elapsed_ms = std::chrono::duration<double, std::milli>(stop - start).count();
        const double avg_ms = elapsed_ms / opts.iterations;
        const double sum = checksum(output);
        const int threads = get_thread_count();

        if (!opts.output_path.empty()) {
            write_pgm(output, opts.output_path);
        }

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "mode: " << opts.mode << "\n";
        std::cout << "image_width: " << input.width << "\n";
        std::cout << "image_height: " << input.height << "\n";
        std::cout << "filter: " << kernel.name << "\n";
        std::cout << "kernel_size: " << kernel.size << "\n";
        std::cout << "iterations: " << opts.iterations << "\n";
        std::cout << "threads: " << threads << "\n";
        std::cout << "average_time_ms: " << avg_ms << "\n";
        std::cout << "checksum: " << sum << "\n";
        if (!opts.output_path.empty()) {
            std::cout << "wrote_output: " << opts.output_path << "\n";
        }
        std::cout << "CSV," << threads << ',' << input.width << ',' << input.height << ','
                  << kernel.name << ',' << opts.iterations << ',' << avg_ms << ',' << sum << "\n";

        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
