#include "BallDetector.hpp"
#include "Tracker.hpp"
#include <chrono>
#include <iostream>
#include <opencv2/opencv.hpp>
#include <string>

int main(int argc, char *argv[]) {
    if (argc < 2) {
        std::cerr << "Usage: " << argv[0] << " <server_url>" << std::endl;
        return -1;
    }

    // Set up the video capture from the server URL
    const std::string server_url = std::string(argv[1]) + "/video";
    cv::VideoCapture cap(server_url);

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 60);
    cap.set(cv::CAP_PROP_AUTOFOCUS, 1);

    // Create a detector to detect the ball
    BallConfig blue_ball(cv::Scalar(105, 60, 50), cv::Scalar(115, 255, 200));
    BallDetector detector(blue_ball);

    // Create a tracker to track the ball over time
    Tracker tracker;

    // For performance measurement
    int64_t iterations = 0;
    std::chrono::steady_clock::duration total_duration;

    cv::Mat frame;
    while (cap.read(frame)) {
        if (frame.empty()) {
            std::cerr << "Error: Could not read frame" << std::endl;
            break;
        }

        // cv::Mat display_frame = detector.ball_mask(frame);
        // cv::imshow("Test Frame", display_frame);
        cv::Mat display_frame = frame.clone();

        auto start = std::chrono::steady_clock::now();

        std::vector<BallDetection> detections;
        detector.detect(frame, detections);

        // Update the tracker with the detected balls
        const std::vector<Track> tracks = tracker.update(detections, frame);

        auto end = std::chrono::steady_clock::now();
        total_duration += (end - start);
        ++iterations;

        // cv::Mat display_frame = cv::Mat::zeros(frame.size(), frame.type());
        for (const auto &track : tracks) {
            cv::rectangle(display_frame, track.rect, cv::Scalar(0, 255, 0), 2);
            cv::putText(display_frame, std::to_string(track.id),
                        cv::Point(track.rect.x, track.rect.y - 5),
                        cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0),
                        2);
        }

        cv::imshow("Camera", display_frame);

        char key = static_cast<char>(cv::waitKey(1));
        if (key == '9' || key == 27) {
            break;
        }
    }

    std::chrono::duration<double, std::milli> total_ms = total_duration;
    double avg_ms = total_ms.count() / iterations;
    std::cout << "Average: " << avg_ms << " ms (" << avg_ms * 1000.0
              << " us)\n";

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
