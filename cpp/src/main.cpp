#include <opencv2/opencv.hpp>
#include <motcpp/trackers/bytetrack.hpp>
#include <string>
#include <iostream>
#include "BallDetector.hpp"

int main()
{
    // Set up the video capture from the server URL
    std::string server_url = "http://192.168.224.147:50000/video";
    cv::VideoCapture cap(server_url);

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 60);
    cap.set(cv::CAP_PROP_AUTOFOCUS, 1);

    // Create a detector to detect the ball
    BallConfig blue_ball(cv::Scalar(100, 100, 100), cv::Scalar(130, 255, 255));
    BallDetector detector(blue_ball);

    // Create a tracker to track objects over time
    motcpp::trackers::ByteTrack tracker;

    cv::Mat frame;
    while (cap.read(frame))
    {
        if (frame.empty())
        {
            std::cerr << "Error: Could not read frame" << std::endl;
            break;
        }

        std::vector<cv::Rect> bounding_boxes;
        detector.detect(frame, bounding_boxes);

        for (const auto &box : bounding_boxes)
        {
            cv::rectangle(frame, box, cv::Scalar(0, 255, 0), 2);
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
