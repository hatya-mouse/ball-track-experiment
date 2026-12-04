#include <opencv2/opencv.hpp>
#include "BallDetector.hpp"

void BallDetector::detect(const cv::Mat &frame, std::vector<cv::Rect> &bounding_boxes)
{
    cv::Mat hsv_frame;
    cv::cvtColor(frame, hsv_frame, cv::COLOR_BGR2HSV);

    cv::Mat mask;
    cv::inRange(hsv_frame, ball.lower_color, ball.upper_color, mask);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Collect bounding boxes for detected contours
    for (const auto &contour : contours)
    {
        double area = cv::contourArea(contour);
        if (area > CONTOUR_AREA_THRESHOLD)
        {
            cv::Rect bounding_box = cv::boundingRect(contour);
            bounding_boxes.push_back(bounding_box);
        }
    }
}
