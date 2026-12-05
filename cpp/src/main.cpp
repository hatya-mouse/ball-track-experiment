#include <opencv2/opencv.hpp>
#include <string>
#include <iostream>
#include "BallDetector.hpp"

int main(int argc, char *argv[])
{
    if (argc < 2)
    {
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

    cv::Mat frame;
    while (cap.read(frame))
    {
        if (frame.empty())
        {
            std::cerr << "Error: Could not read frame" << std::endl;
            break;
        }

        // cv::Mat test_frame = detector.ball_mask(frame);
        // cv::imshow("Test Frame", test_frame);

        std::vector<BallDetection> detections;
        detector.detect(frame, detections);

        for (const auto &detection : detections)
        {
            cv::rectangle(frame, detection.bounding_box, cv::Scalar(0, 255, 0), 2);
            cv::putText(frame, "Circularity: " + std::to_string(detection.circularity), detection.bounding_box.tl(), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 255, 0), 1);
        }

        cv::imshow("Camera", frame);

        char key = static_cast<char>(cv::waitKey(1));
        if (key == '9' || key == 27)
        {
            break;
        }
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
