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
#include <mpi.h>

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
        << "  mpirun -np P ./convolution_mpi --mode synthetic --width W --height H --filter FILTER --iterations N [--check]\n\n"
        << "Supported filters: box3, gaussian3, gaussian5, sharpen3, edge3\n"
        << "Note: height must be divisible by number of MPI ranks.\n";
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
    if (opts.mode == "synthetic" && (opts.width <= 0 || opts.height <= 0)) {
        fail("Synthetic mode requires positive --width and --height");
    }
    if (opts.mode == "file" && opts.input_path.empty()) {
        fail("File mode requires --input");
    }

    return opts;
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

std::string read_token(std::istream& in) {
    std::string token;
    while (true) {
        if (!(in >> token)) fail("Unexpected end of file while reading PGM");
        if (!token.empty() && token[0] == '#') {
            std::string rest;
            std::getline(in, rest);
            continue;
        }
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
        for (int i = 0; i < width * height; ++i) {
            image.pixels[static_cast<size_t>(i)] = static_cast<float>(std::stoi(read_token(in)));
        }
    } else {
        char sep = '\0';
        in.get(sep);
        std::vector<unsigned char> buf(static_cast<size_t>(width) * height);
        in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
        for (size_t i = 0; i < buf.size(); ++i) {
            image.pixels[i] = static_cast<float>(buf[i]);
        }
    }
    return image;
}

void write_pgm(const Image& image, const std::string& path) {
    std::ofstream out(path, std::ios::binary);
    if (!out) fail("Could not open output image: " + path);
    out << "P5\n" << image.width << ' ' << image.height << "\n255\n";
    std::vector<unsigned char> buf(image.pixels.size());
    for (size_t i = 0; i < image.pixels.size(); ++i) {
        buf[i] = static_cast<unsigned char>(std::lround(std::clamp(image.pixels[i], 0.0f, 255.0f)));
    }
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
}

Kernel make_kernel(const std::string& name) {
    if (name == "box3") {
        return {name, 3, {
            1.0f/9, 1.0f/9, 1.0f/9,
            1.0f/9, 1.0f/9, 1.0f/9,
            1.0f/9, 1.0f/9, 1.0f/9
        }};
    }
    if (name == "gaussian3") {
        return {name, 3, {
            1.0f/16, 2.0f/16, 1.0f/16,
            2.0f/16, 4.0f/16, 2.0f/16,
            1.0f/16, 2.0f/16, 1.0f/16
        }};
    }
    if (name == "gaussian5") {
        return {name, 5, {
            1.0f/273,  4.0f/273,  7.0f/273,  4.0f/273, 1.0f/273,
            4.0f/273, 16.0f/273, 26.0f/273, 16.0f/273, 4.0f/273,
            7.0f/273, 26.0f/273, 41.0f/273, 26.0f/273, 7.0f/273,
            4.0f/273, 16.0f/273, 26.0f/273, 16.0f/273, 4.0f/273,
            1.0f/273,  4.0f/273,  7.0f/273,  4.0f/273, 1.0f/273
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
    fail("Unknown filter: " + name);
}

// Convolve a portion of the image. Output rows [out_row_start, out_row_start+out_rows).
// Input 'extended' has height = out_rows + 2*radius, where rows [radius, radius+out_rows)
// correspond to the actual data; rows 0..radius-1 and radius+out_rows..end are halos.
void convolve_local(const Image& extended, Image& local_out,
                    const Kernel& kernel, int out_rows) {
    const int width = extended.width;
    const int ksize = kernel.size;
    const int radius = ksize / 2;
    // extended.height == out_rows + 2*radius

    for (int y = 0; y < out_rows; ++y) {
        for (int x = 0; x < width; ++x) {
            float sum = 0.0f;
            for (int ky = 0; ky < ksize; ++ky) {
                // In extended coordinates, actual row y maps to extended row y+radius
                const int iy = (y + radius) + ky - radius;  // = y + ky
                if (iy < 0 || iy >= extended.height) continue;
                const int kernel_row = ky * ksize;
                for (int kx = 0; kx < ksize; ++kx) {
                    const int ix = x + kx - radius;
                    if (ix < 0 || ix >= width) continue;
                    sum += extended.pixels[static_cast<size_t>(iy) * width + ix] *
                           kernel.weights[static_cast<size_t>(kernel_row + kx)];
                }
            }
            local_out.pixels[static_cast<size_t>(y) * width + x] = sum;
        }
    }
}

// Serial reference for correctness check (rank 0 only)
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
                if (iy < 0 || iy >= height) continue;
                const int input_row = iy * width;
                const int kernel_row = ky * ksize;
                for (int kx = 0; kx < ksize; ++kx) {
                    const int ix = x + kx - radius;
                    if (ix < 0 || ix >= width) continue;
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

int main(int argc, char* argv[]) {
    MPI_Init(&argc, &argv);

    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    try {
        Options opts = parse_args(argc, argv);

        // Broadcast options from rank 0
        {
            int buf[4] = {opts.width, opts.height, opts.iterations, static_cast<int>(opts.check)};
            MPI_Bcast(buf, 4, MPI_INT, 0, MPI_COMM_WORLD);
            opts.width = buf[0];
            opts.height = buf[1];
            opts.iterations = buf[2];
            opts.check = (buf[3] != 0);

            int filter_len = static_cast<int>(opts.filter.size()) + 1;
            MPI_Bcast(&filter_len, 1, MPI_INT, 0, MPI_COMM_WORLD);
            std::vector<char> fbuf(static_cast<size_t>(filter_len));
            if (rank == 0) {
                std::copy(opts.filter.begin(), opts.filter.end(), fbuf.begin());
                fbuf[static_cast<size_t>(filter_len - 1)] = '\0';
            }
            MPI_Bcast(fbuf.data(), filter_len, MPI_CHAR, 0, MPI_COMM_WORLD);
            if (rank != 0) opts.filter = std::string(fbuf.data());
        }

        const Kernel kernel = make_kernel(opts.filter);
        const int width = opts.width;
        const int height = opts.height;
        const int radius = kernel.size / 2;

        if (height % size != 0) {
            if (rank == 0) {
                std::cerr << "Error: height (" << height << ") must be divisible by number of ranks (" << size << ")\n";
            }
            MPI_Finalize();
            return 1;
        }

        const int local_height = height / size;

        // Rank 0 generates the full input image
        Image full_input;
        if (rank == 0) {
            if (opts.mode == "synthetic") {
                full_input = make_synthetic_image(width, height);
            } else {
                full_input = read_pgm(opts.input_path);
            }
        } else {
            full_input = Image(0, width);
        }

        // Each rank allocates an extended image: (local_height + 2*radius) rows
        const int ext_height = local_height + 2 * radius;
        Image extended(ext_height, width);  // initialized to 0.0f (zero padding at boundaries)
        Image local_out(local_height, width);
        Image full_output;
        if (rank == 0) full_output = Image(height, width);

        // Timings accumulated over iterations
        double total_ms = 0.0;

        // Optionally run serial reference for correctness check
        Image ref_output;
        if (opts.check && rank == 0) {
            ref_output = Image(height, width);
            convolve_serial(full_input, ref_output, kernel);
        }

        // Warm-up iteration (not timed)
        {
            // Scatter rows from rank 0 into extended[radius..radius+local_height)
            MPI_Scatter(
                rank == 0 ? full_input.pixels.data() : nullptr,
                local_height * width, MPI_FLOAT,
                extended.pixels.data() + static_cast<size_t>(radius) * width,
                local_height * width, MPI_FLOAT,
                0, MPI_COMM_WORLD
            );

            int up   = (rank > 0)        ? rank - 1 : MPI_PROC_NULL;
            int down = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

            // Send my top local rows up; receive from above into top halo
            MPI_Sendrecv(
                extended.pixels.data() + static_cast<size_t>(radius) * width,
                radius * width, MPI_FLOAT, up, 0,
                extended.pixels.data(),
                radius * width, MPI_FLOAT, up, 1,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            // Send my bottom local rows down; receive from below into bottom halo
            MPI_Sendrecv(
                extended.pixels.data() + static_cast<size_t>(radius + local_height - radius) * width,
                radius * width, MPI_FLOAT, down, 1,
                extended.pixels.data() + static_cast<size_t>(radius + local_height) * width,
                radius * width, MPI_FLOAT, down, 0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            convolve_local(extended, local_out, kernel, local_height);
        }

        // Timed iterations
        MPI_Barrier(MPI_COMM_WORLD);
        const double t_start = MPI_Wtime();

        for (int iter = 0; iter < opts.iterations; ++iter) {
            MPI_Scatter(
                rank == 0 ? full_input.pixels.data() : nullptr,
                local_height * width, MPI_FLOAT,
                extended.pixels.data() + static_cast<size_t>(radius) * width,
                local_height * width, MPI_FLOAT,
                0, MPI_COMM_WORLD
            );

            int up   = (rank > 0)        ? rank - 1 : MPI_PROC_NULL;
            int down = (rank < size - 1) ? rank + 1 : MPI_PROC_NULL;

            MPI_Sendrecv(
                extended.pixels.data() + static_cast<size_t>(radius) * width,
                radius * width, MPI_FLOAT, up, 0,
                extended.pixels.data(),
                radius * width, MPI_FLOAT, up, 1,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            MPI_Sendrecv(
                extended.pixels.data() + static_cast<size_t>(radius + local_height - radius) * width,
                radius * width, MPI_FLOAT, down, 1,
                extended.pixels.data() + static_cast<size_t>(radius + local_height) * width,
                radius * width, MPI_FLOAT, down, 0,
                MPI_COMM_WORLD, MPI_STATUS_IGNORE
            );

            convolve_local(extended, local_out, kernel, local_height);
        }

        MPI_Barrier(MPI_COMM_WORLD);
        const double t_stop = MPI_Wtime();
        total_ms = (t_stop - t_start) * 1000.0;

        // Gather results to rank 0
        MPI_Gather(
            local_out.pixels.data(), local_height * width, MPI_FLOAT,
            rank == 0 ? full_output.pixels.data() : nullptr,
            local_height * width, MPI_FLOAT,
            0, MPI_COMM_WORLD
        );

        if (rank == 0) {
            if (opts.check) {
                float max_diff = 0.0f;
                for (size_t i = 0; i < full_output.pixels.size(); ++i) {
                    max_diff = std::max(max_diff, std::fabs(full_output.pixels[i] - ref_output.pixels[i]));
                }
                std::cout << "verification_max_abs_diff: " << max_diff << "\n";
            }

            if (!opts.output_path.empty()) {
                write_pgm(full_output, opts.output_path);
            }

            const double avg_ms = total_ms / opts.iterations;
            const double sum = checksum(full_output);

            std::cout << std::fixed << std::setprecision(6);
            std::cout << "mode: " << opts.mode << "\n";
            std::cout << "image_width: " << width << "\n";
            std::cout << "image_height: " << height << "\n";
            std::cout << "filter: " << kernel.name << "\n";
            std::cout << "kernel_size: " << kernel.size << "\n";
            std::cout << "iterations: " << opts.iterations << "\n";
            std::cout << "ranks: " << size << "\n";
            std::cout << "average_time_ms: " << avg_ms << "\n";
            std::cout << "checksum: " << sum << "\n";
            std::cout << "CSV," << size << ',' << width << ',' << height << ','
                      << kernel.name << ',' << opts.iterations << ',' << avg_ms << ',' << sum << "\n";
        }

    } catch (const std::exception& e) {
        if (rank == 0) std::cerr << e.what() << '\n';
        MPI_Finalize();
        return 1;
    }

    MPI_Finalize();
    return 0;
}
