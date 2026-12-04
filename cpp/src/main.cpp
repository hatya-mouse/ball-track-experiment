#include <opencv2/opencv.hpp>
#include <string>
#include <iostream>

int main()
{
    std::string server_url = "http://192.168.224.147:50000/video";
    cv::VideoCapture cap(server_url);

    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    cap.set(cv::CAP_PROP_FPS, 60);
    cap.set(cv::CAP_PROP_AUTOFOCUS, 1);

    cv::Mat frame;
    while (cap.isOpened())
    {
        cap >> frame;

        if (frame.empty())
        {
            std::cerr << "Error: Could not read frame" << std::endl;
            break;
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
