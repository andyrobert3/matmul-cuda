#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

#include "cublas.cuh"
#include "kernels.cuh"
#include "support.h"

namespace matmul {
namespace {

constexpr const char* kCorrectnessHeader =
    "variant,case,M,N,K,seed,max_abs_error,max_rel_error,passed,checksum";
constexpr const char* kSamplesHeader =
    "run_id,round,variant,scope,M,N,K,seed,rep,elapsed_ms";

enum class Command { Check, CheckScale, Run };
enum class Variant { Cpu, CudaColumns, CudaRows, Cublas };

struct Options {
    Command command = Command::Check;
    Variant variant = Variant::Cpu;
    Shape shape{0, 0, 0};
    int warmup = 0;
    int repetitions = 0;
    int round = 0;
    std::uint32_t seed = 42;
    std::string run_id;
    std::string output;
};

struct CorrectnessRow {
    // The implementation under test. Cross-variant cases record the one being checked,
    // not the one it is checked against, which the case name carries instead.
    const char* variant_label;
    std::string case_name;
    Shape shape;
    std::uint32_t seed;
    Comparison comparison;
    double checksum;
};

const char* variant_name(Variant variant) {
    switch (variant) {
        case Variant::Cpu: return "cpu";
        case Variant::CudaColumns: return "cuda-cols";
        case Variant::CudaRows: return "cuda-rows";
        case Variant::Cublas: return "cublas";
    }
    throw std::logic_error("unhandled variant");
}

Variant parse_variant(std::string_view value) {
    if (value == "cpu") return Variant::Cpu;
    if (value == "cuda-cols") return Variant::CudaColumns;
    if (value == "cuda-rows") return Variant::CudaRows;
    if (value == "cublas") return Variant::Cublas;
    throw std::invalid_argument("unknown --variant '" + std::string(value) +
                                "' (expected cpu|cuda-cols|cuda-rows|cublas)");
}

[[noreturn]] void usage_error(const std::string& message) {
    throw std::invalid_argument(message + "\nRun 'matmul_bench --help' for usage.");
}

void print_usage(std::ostream& stream) {
    stream <<
        "Usage:\n"
        "  matmul_bench check --variant cpu|cuda-cols|cuda-rows|cublas\n"
        "    --output FILE [--seed 42]\n\n"
        "  matmul_bench check-scale --m M --n N --k K\n"
        "    --output FILE [--seed 42]\n\n"
        "  matmul_bench run --variant cpu|cuda-cols|cuda-rows|cublas\n"
        "    --m M --n N --k K --warmup COUNT --repetitions COUNT\n"
        "    --seed SEED --run-id ID --round NUMBER --output samples.csv\n\n"
        "check appends three correctness rows for one variant; check-scale appends two\n"
        "cross-variant rows at a benchmark shape; run appends one row per repetition.\n";
}

template <typename Integer>
Integer parse_integer(std::string_view value, const char* flag) {
    Integer parsed{};
    const char* begin = value.data();
    const char* end = value.data() + value.size();
    const auto result = std::from_chars(begin, end, parsed);
    if (value.empty() || result.ec != std::errc{} || result.ptr != end) {
        usage_error(std::string("invalid integer for ") + flag + ": '" +
                    std::string(value) + "'");
    }
    return parsed;
}

void require_csv_safe(std::string_view value, const char* flag) {
    if (value.empty()) {
        usage_error(std::string(flag) + " must not be empty");
    }
    if (value.find_first_of(",\"\r\n") != std::string_view::npos) {
        usage_error(std::string(flag) + " must not contain commas, quotes, or newlines");
    }
}

void validate_shape(const Shape& shape) {
    if (shape.m <= 0 || shape.n <= 0 || shape.k <= 0) {
        usage_error("--m, --n, and --k must be positive");
    }
    (void)checked_count(shape.m, shape.k);
    (void)checked_count(shape.k, shape.n);
    (void)checked_count(shape.m, shape.n);
}

Options parse_options(int argc, char** argv) {
    if (argc < 2) {
        usage_error("missing subcommand");
    }

    Options options;
    const std::string_view command = argv[1];
    if (command == "check") {
        options.command = Command::Check;
    } else if (command == "check-scale") {
        options.command = Command::CheckScale;
    } else if (command == "run") {
        options.command = Command::Run;
    } else {
        usage_error("unknown subcommand '" + std::string(command) +
                    "' (expected check, check-scale, or run)");
    }

    bool saw_variant = false;
    bool saw_output = false;
    bool saw_m = false;
    bool saw_n = false;
    bool saw_k = false;
    bool saw_warmup = false;
    bool saw_repetitions = false;
    bool saw_seed = false;
    bool saw_run_id = false;
    bool saw_round = false;
    std::unordered_set<std::string> flags;

    for (int index = 2; index < argc; index += 2) {
        const std::string flag = argv[index];
        if (flag.rfind("--", 0) != 0) {
            usage_error("expected a flag, got '" + flag + "'");
        }
        if (index + 1 >= argc) {
            usage_error("missing value for " + flag);
        }
        if (!flags.insert(flag).second) {
            usage_error("duplicate flag " + flag);
        }
        const std::string_view value = argv[index + 1];

        if (flag == "--variant") {
            options.variant = parse_variant(value);
            saw_variant = true;
        } else if (flag == "--output") {
            options.output = value;
            saw_output = true;
        } else if (flag == "--m") {
            options.shape.m = parse_integer<int>(value, "--m");
            saw_m = true;
        } else if (flag == "--n") {
            options.shape.n = parse_integer<int>(value, "--n");
            saw_n = true;
        } else if (flag == "--k") {
            options.shape.k = parse_integer<int>(value, "--k");
            saw_k = true;
        } else if (flag == "--warmup") {
            options.warmup = parse_integer<int>(value, "--warmup");
            saw_warmup = true;
        } else if (flag == "--repetitions") {
            options.repetitions = parse_integer<int>(value, "--repetitions");
            saw_repetitions = true;
        } else if (flag == "--seed") {
            options.seed = parse_integer<std::uint32_t>(value, "--seed");
            saw_seed = true;
        } else if (flag == "--run-id") {
            options.run_id = value;
            saw_run_id = true;
        } else if (flag == "--round") {
            options.round = parse_integer<int>(value, "--round");
            saw_round = true;
        } else {
            usage_error("unknown flag " + flag);
        }
    }

    if (!saw_output) {
        usage_error("--output is required");
    }
    // check-scale compares the GPU variants against each other, so it takes no --variant.
    if (!saw_variant && options.command != Command::CheckScale) {
        usage_error("--variant is required");
    }
    if (options.output.empty()) {
        usage_error("--output must not be empty");
    }

    if (options.command == Command::Check) {
        if (saw_m || saw_n || saw_k || saw_warmup || saw_repetitions || saw_run_id || saw_round) {
            usage_error("check accepts only --variant, --output, and optional --seed");
        }
        return options;
    }

    if (options.command == Command::CheckScale) {
        if (saw_variant || saw_warmup || saw_repetitions || saw_run_id || saw_round) {
            usage_error("check-scale accepts only --m, --n, --k, --output, and optional --seed");
        }
        if (!saw_m || !saw_n || !saw_k) {
            usage_error("check-scale requires --m, --n, and --k");
        }
        validate_shape(options.shape);
        return options;
    }

    if (!saw_m || !saw_n || !saw_k || !saw_warmup || !saw_repetitions ||
        !saw_seed || !saw_run_id || !saw_round) {
        usage_error("run requires --m, --n, --k, --warmup, --repetitions, --seed, "
                    "--run-id, and --round");
    }
    validate_shape(options.shape);
    if (options.warmup < 0) {
        usage_error("--warmup must be non-negative");
    }
    if (options.repetitions <= 0) {
        usage_error("--repetitions must be positive");
    }
    if (options.round <= 0) {
        usage_error("--round must be positive");
    }
    require_csv_safe(options.run_id, "--run-id");
    return options;
}

class CsvAppender {
public:
    CsvAppender(const std::string& path, const char* expected_header) {
        bool needs_header = true;
        {
            std::ifstream existing(path, std::ios::binary);
            if (existing) {
                std::string header;
                std::getline(existing, header);
                if (!header.empty() && header.back() == '\r') {
                    header.pop_back();
                }
                if (!header.empty()) {
                    needs_header = false;
                    if (header != expected_header) {
                        throw std::runtime_error("refusing to append to '" + path +
                                                 "': CSV header does not match expected schema");
                    }
                    existing.seekg(0, std::ios::end);
                    const std::streamoff size = existing.tellg();
                    existing.seekg(size - 1);
                    char final_character = '\0';
                    existing.get(final_character);
                    if (final_character != '\n') {
                        throw std::runtime_error("refusing to append to '" + path +
                                                 "': existing CSV does not end with a newline");
                    }
                } else {
                    existing.clear();
                    existing.seekg(0, std::ios::end);
                    if (existing.tellg() > 0) {
                        throw std::runtime_error("refusing to append to '" + path +
                                                 "': existing CSV has an empty header");
                    }
                }
            }
        }

        output_.open(path, std::ios::out | std::ios::app);
        output_.imbue(std::locale::classic());
        if (!output_) {
            throw std::runtime_error("could not open output file '" + path + "'");
        }
        if (needs_header) {
            output_ << expected_header << '\n';
            ensure_good(path);
        }
        path_ = path;
    }

    void append(const std::string& row) {
        output_ << row << '\n';
        output_.flush();
        ensure_good(path_);
    }

private:
    void ensure_good(const std::string& path) {
        if (!output_) {
            throw std::runtime_error("failed while writing output file '" + path + "'");
        }
    }

    std::ofstream output_;
    std::string path_;
};

std::string number(double value) {
    std::ostringstream stream;
    stream.imbue(std::locale::classic());
    stream << std::setprecision(std::numeric_limits<double>::max_digits10) << value;
    return stream.str();
}

void ensure_device_for(Variant variant) {
    if (variant != Variant::Cpu) {
        require_cuda_device();
    }
}

std::vector<float> compute_once(Variant variant, const Inputs& inputs, const Shape& shape) {
    std::vector<float> output(checked_count(shape.m, shape.n),
                              std::numeric_limits<float>::quiet_NaN());
    if (variant == Variant::Cpu) {
        matmul_cpu(inputs.a.data(), inputs.b.data(), output.data(), shape.m, shape.n, shape.k);
        compiler_barrier(output.data());
        return output;
    }

    CudaStream stream;
    DeviceMatrices device(shape);
    upload_inputs(device, inputs, stream.get());
    stream.synchronize();

    if (variant == Variant::CudaColumns) {
        launch_x_columns(device, shape, stream.get());
        stream.synchronize();
    } else if (variant == Variant::CudaRows) {
        launch_x_rows(device, shape, stream.get());
        stream.synchronize();
    } else {
        CublasContext context(stream.get());
        context.gemm(device, shape);
        stream.synchronize();
    }
    download_output(output, device, stream.get());
    stream.synchronize();
    return output;
}

CorrectnessRow check_case(Variant variant, std::string case_name, const Shape& shape,
                          std::uint32_t seed, Inputs inputs) {
    const std::vector<float> reference = reference_matmul(inputs, shape);
    const std::vector<float> observed = compute_once(variant, inputs, shape);
    return {variant_name(variant), std::move(case_name), shape, seed,
            compare(observed, reference), checksum(observed)};
}

int emit_rows(const Options& options, const std::vector<CorrectnessRow>& rows) {
    CsvAppender csv(options.output, kCorrectnessHeader);
    bool all_passed = true;
    for (const CorrectnessRow& row : rows) {
        std::ostringstream line;
        line.imbue(std::locale::classic());
        line << row.variant_label << ',' << row.case_name << ','
             << row.shape.m << ',' << row.shape.n << ',' << row.shape.k << ','
             << row.seed << ',' << number(row.comparison.max_abs_error) << ','
             << number(row.comparison.max_rel_error) << ','
             << (row.comparison.passed ? "true" : "false") << ',' << number(row.checksum);
        csv.append(line.str());

        std::cerr << row.variant_label << ' ' << row.case_name << ": "
                  << (row.comparison.passed ? "PASS" : "FAIL")
                  << " max_abs_error=" << number(row.comparison.max_abs_error)
                  << " max_rel_error=" << number(row.comparison.max_rel_error)
                  << " checksum=" << number(row.checksum) << '\n';
        if (!row.comparison.passed) {
            const std::size_t row_index = row.comparison.worst_index /
                                          static_cast<std::size_t>(row.shape.n);
            const std::size_t col_index = row.comparison.worst_index %
                                          static_cast<std::size_t>(row.shape.n);
            std::cerr << "  worst element (" << row_index << ',' << col_index
                      << "): observed=" << number(row.comparison.observed_value)
                      << " reference=" << number(row.comparison.reference_value) << '\n';
            all_passed = false;
        }
    }
    return all_passed ? EXIT_SUCCESS : EXIT_FAILURE;
}

int run_check(const Options& options) {
    ensure_device_for(options.variant);
    std::vector<CorrectnessRow> rows;
    rows.push_back(check_case(options.variant, "tiny", Shape{4, 4, 4}, options.seed,
                              make_tiny_inputs()));
    // Smaller than a warp in every dimension, so most lanes of the one block are masked off.
    const Shape sub_warp{7, 3, 11};
    rows.push_back(check_case(options.variant, "sub_warp", sub_warp, options.seed,
                              make_random_inputs(sub_warp, options.seed)));
    const Shape non_aligned{257, 131, 65};
    rows.push_back(check_case(options.variant, "non_aligned", non_aligned, options.seed,
                              make_random_inputs(non_aligned, options.seed)));
    return emit_rows(options, rows);
}

int run_check_scale(const Options& options) {
    require_cuda_device();
    const Inputs inputs = make_random_inputs(options.shape, options.seed);
    const std::vector<float> cols = compute_once(Variant::CudaColumns, inputs, options.shape);
    const std::vector<float> rows_out = compute_once(Variant::CudaRows, inputs, options.shape);
    const std::vector<float> library = compute_once(Variant::Cublas, inputs, options.shape);

    return emit_rows(options, {
        {variant_name(Variant::CudaRows), "scale_exact_vs_cols", options.shape, options.seed,
         compare(rows_out, cols, 0.0, 0.0), checksum(rows_out)},
        {variant_name(Variant::CudaColumns), "scale_vs_cublas", options.shape, options.seed,
         compare(cols, library), checksum(cols)},
    });
}

struct TimedResult {
    std::vector<double> samples;
    double checksum;
};

TimedResult benchmark_variant(const Options& options, const Inputs& inputs) {
    std::vector<float> output(checked_count(options.shape.m, options.shape.n), 0.0f);
    std::vector<double> samples;

    if (options.variant == Variant::Cpu) {
        samples = time_cpu(
            [&] {
                matmul_cpu(inputs.a.data(), inputs.b.data(), output.data(),
                           options.shape.m, options.shape.n, options.shape.k);
            },
            output.data(), options.warmup, options.repetitions);
    } else {
        CudaStream stream;
        DeviceMatrices device(options.shape);
        upload_inputs(device, inputs, stream.get());
        stream.synchronize();

        if (options.variant == Variant::Cublas) {
            CublasContext context(stream.get());
            samples = time_gpu([&] { context.gemm(device, options.shape); }, stream.get(),
                               options.warmup, options.repetitions);
        } else if (options.variant == Variant::CudaColumns) {
            samples = time_gpu([&] { launch_x_columns(device, options.shape, stream.get()); },
                               stream.get(), options.warmup, options.repetitions);
        } else {
            samples = time_gpu([&] { launch_x_rows(device, options.shape, stream.get()); },
                               stream.get(), options.warmup, options.repetitions);
        }

        download_output(output, device, stream.get());
        stream.synchronize();
    }

    const double result_checksum = checksum(output);
    consume_checksum(result_checksum);
    if (!std::isfinite(result_checksum)) {
        throw std::runtime_error("timed output has a non-finite checksum; samples were not written");
    }
    return {std::move(samples), result_checksum};
}

int run_benchmark(const Options& options) {
    ensure_device_for(options.variant);
    const Inputs inputs = make_random_inputs(options.shape, options.seed);
    const TimedResult result = benchmark_variant(options, inputs);
    const char* scope = options.variant == Variant::Cpu ? "compute_only" : "kernel_only";

    CsvAppender csv(options.output, kSamplesHeader);
    for (std::size_t rep = 0; rep < result.samples.size(); ++rep) {
        std::ostringstream line;
        line.imbue(std::locale::classic());
        line << options.run_id << ',' << options.round << ',' << variant_name(options.variant)
             << ',' << scope << ',' << options.shape.m << ',' << options.shape.n << ','
             << options.shape.k << ',' << options.seed << ',' << (rep + 1U) << ','
             << number(result.samples[rep]);
        csv.append(line.str());
    }

    std::cerr << variant_name(options.variant) << " M=" << options.shape.m
              << " N=" << options.shape.n << " K=" << options.shape.k
              << " samples=" << result.samples.size()
              << " checksum=" << number(result.checksum) << '\n';
    return EXIT_SUCCESS;
}

}  // namespace
}  // namespace matmul

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        matmul::print_usage(std::cout);
        return EXIT_SUCCESS;
    }

    try {
        matmul::verify_nonfinite_rejection();
        const matmul::Options options = matmul::parse_options(argc, argv);
        if (options.command == matmul::Command::Check) return matmul::run_check(options);
        if (options.command == matmul::Command::CheckScale) return matmul::run_check_scale(options);
        return matmul::run_benchmark(options);
    } catch (const std::invalid_argument& error) {
        std::cerr << "argument error: " << error.what() << '\n';
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << '\n';
        return 2;
    }
}
