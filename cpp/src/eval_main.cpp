#include "BallDetector.hpp"
#include "Tracker.hpp"
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <sstream>
#include <string>
#include <vector>

namespace {

struct EvalOptions {
    std::string input_path;
    std::string out_dir;
    cv::Scalar hsv_lower = cv::Scalar(105, 60, 50);
    cv::Scalar hsv_upper = cv::Scalar(115, 255, 200);
    int64_t max_frames = 0; // 0 means all frames
};

void print_usage(const char *prog) {
    std::cerr << "Usage: " << prog
              << " --input <video_path> --out-dir <output_dir>\n"
              << "       [--hsv-lower H,S,V] [--hsv-upper H,S,V]"
              << " [--max-frames N]\n";
}

bool parse_scalar(const std::string &value, cv::Scalar &out) {
    std::stringstream ss(value);
    std::string token;
    double vals[3] = {0.0, 0.0, 0.0};
    int idx = 0;

    while (std::getline(ss, token, ',')) {
        if (idx >= 3)
            return false;
        try {
            size_t pos = 0;
            vals[idx] = std::stod(token, &pos);
            if (pos != token.size())
                return false;
        } catch (...) {
            return false;
        }
        ++idx;
    }

    if (idx != 3)
        return false;

    out = cv::Scalar(vals[0], vals[1], vals[2]);
    return true;
}

bool parse_args(int argc, char *argv[], EvalOptions &opts) {
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (arg == "--input" && i + 1 < argc) {
            opts.input_path = argv[++i];
        } else if (arg == "--out-dir" && i + 1 < argc) {
            opts.out_dir = argv[++i];
        } else if (arg == "--hsv-lower" && i + 1 < argc) {
            if (!parse_scalar(argv[++i], opts.hsv_lower)) {
                std::cerr << "Error: Invalid --hsv-lower format. Expected H,S,V\n";
                return false;
            }
        } else if (arg == "--hsv-upper" && i + 1 < argc) {
            if (!parse_scalar(argv[++i], opts.hsv_upper)) {
                std::cerr << "Error: Invalid --hsv-upper format. Expected H,S,V\n";
                return false;
            }
        } else if (arg == "--max-frames" && i + 1 < argc) {
            try {
                opts.max_frames = std::stoll(argv[++i]);
                if (opts.max_frames < 0)
                    return false;
            } catch (...) {
                std::cerr << "Error: Invalid --max-frames value\n";
                return false;
            }
        } else {
            std::cerr << "Error: Unknown or incomplete argument: " << arg << "\n";
            return false;
        }
    }

    if (opts.input_path.empty() || opts.out_dir.empty()) {
        std::cerr << "Error: --input and --out-dir are required\n";
        return false;
    }
    return true;
}

std::string json_escape(const std::string &s) {
    std::ostringstream oss;
    for (unsigned char c : s) {
        switch (c) {
        case '"':
            oss << "\\\"";
            break;
        case '\\':
            oss << "\\\\";
            break;
        case '\b':
            oss << "\\b";
            break;
        case '\f':
            oss << "\\f";
            break;
        case '\n':
            oss << "\\n";
            break;
        case '\r':
            oss << "\\r";
            break;
        case '\t':
            oss << "\\t";
            break;
        default:
            if (c < 0x20) {
                oss << "\\u" << std::hex << std::setw(4) << std::setfill('0')
                    << static_cast<int>(c) << std::dec;
            } else {
                oss << static_cast<char>(c);
            }
        }
    }
    return oss.str();
}

} // namespace

int main(int argc, char *argv[]) {
    EvalOptions opts;
    if (!parse_args(argc, argv, opts)) {
        print_usage(argv[0]);
        return 1;
    }

    cv::VideoCapture cap(opts.input_path);
    if (!cap.isOpened()) {
        std::cerr << "Error: Could not open video: " << opts.input_path << "\n";
        return 1;
    }

    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(opts.out_dir, ec);
    if (ec) {
        std::cerr << "Error: Could not create output directory '" << opts.out_dir
                  << "': " << ec.message() << "\n";
        return 1;
    }

    const fs::path out_dir(opts.out_dir);
    std::ofstream det_csv(out_dir / "detections.csv");
    std::ofstream track_csv(out_dir / "tracks.csv");
    std::ofstream frame_csv(out_dir / "frames.csv");
    if (!det_csv || !track_csv || !frame_csv) {
        std::cerr << "Error: Could not open output CSV files in " << opts.out_dir
                  << "\n";
        return 1;
    }

    det_csv << "frame,det_idx,x,y,w,h,circularity\n";
    track_csv << "frame,id,x,y,w,h\n";
    frame_csv << "frame,num_detections,num_tracks,detect_ms,track_ms,total_ms\n";

    det_csv << std::fixed << std::setprecision(4);
    track_csv << std::fixed << std::setprecision(4);
    frame_csv << std::fixed << std::setprecision(4);

    BallConfig ball_config(opts.hsv_lower, opts.hsv_upper);
    BallDetector detector(ball_config);
    Tracker tracker;

    const int video_width = static_cast<int>(cap.get(cv::CAP_PROP_FRAME_WIDTH));
    const int video_height =
        static_cast<int>(cap.get(cv::CAP_PROP_FRAME_HEIGHT));
    const double video_fps = cap.get(cv::CAP_PROP_FPS);

    int64_t frame_idx = 0;
    int actual_width = video_width;
    int actual_height = video_height;

    cv::Mat frame;
    while (cap.read(frame)) {
        if (frame.empty())
            break;

        ++frame_idx;
        if (frame_idx == 1) {
            actual_width = frame.cols;
            actual_height = frame.rows;
        }

        const auto t0 = std::chrono::steady_clock::now();
        std::vector<BallDetection> detections;
        detector.detect(frame, detections);
        const auto t1 = std::chrono::steady_clock::now();

        const std::vector<Track> tracks = tracker.update(detections, frame);
        const auto t2 = std::chrono::steady_clock::now();

        const double detect_ms =
            std::chrono::duration<double, std::milli>(t1 - t0).count();
        const double track_ms =
            std::chrono::duration<double, std::milli>(t2 - t1).count();
        const double total_ms = detect_ms + track_ms;

        for (size_t i = 0; i < detections.size(); ++i) {
            const auto &det = detections[i];
            det_csv << frame_idx << ',' << i << ',' << det.bounding_box.x << ','
                    << det.bounding_box.y << ',' << det.bounding_box.width
                    << ',' << det.bounding_box.height << ',' << det.circularity
                    << '\n';
        }

        for (const auto &track : tracks) {
            track_csv << frame_idx << ',' << track.id << ',' << track.rect.x
                      << ',' << track.rect.y << ',' << track.rect.width << ','
                      << track.rect.height << '\n';
        }

        frame_csv << frame_idx << ',' << detections.size() << ','
                  << tracks.size() << ',' << detect_ms << ',' << track_ms << ','
                  << total_ms << '\n';

        if (opts.max_frames > 0 && frame_idx >= opts.max_frames)
            break;
    }

    cap.release();

    if (frame_idx == 0) {
        std::cerr << "Error: No frames could be read from " << opts.input_path
                  << "\n";
        return 1;
    }

    std::ofstream meta_json(out_dir / "meta.json");
    if (!meta_json) {
        std::cerr << "Error: Could not write meta.json in " << opts.out_dir
                  << "\n";
        return 1;
    }
    meta_json << std::fixed << std::setprecision(4);
    meta_json << "{\n"
              << "  \"input\": \"" << json_escape(opts.input_path) << "\",\n"
              << "  \"width\": " << actual_width << ",\n"
              << "  \"height\": " << actual_height << ",\n"
              << "  \"fps\": " << video_fps << ",\n"
              << "  \"frames_processed\": " << frame_idx << ",\n"
              << "  \"hsv_lower\": [" << opts.hsv_lower[0] << ", "
              << opts.hsv_lower[1] << ", " << opts.hsv_lower[2] << "],\n"
              << "  \"hsv_upper\": [" << opts.hsv_upper[0] << ", "
              << opts.hsv_upper[1] << ", " << opts.hsv_upper[2] << "]\n"
              << "}\n";

    return 0;
}
