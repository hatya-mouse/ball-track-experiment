#include <opencv2/opencv.hpp>
#include "BallDetector.hpp"

void BallDetector::detect(const cv::Mat &frame, std::vector<BallDetection> &detections)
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
            double perimeter = cv::arcLength(contour, true);
            double circularity = 4.0 * CV_PI * area / (perimeter * perimeter);
            detections.push_back(BallDetection(bounding_box, circularity));
        }
    }
}
