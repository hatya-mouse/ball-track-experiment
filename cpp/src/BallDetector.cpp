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
        // Skip small contours
        double area = cv::contourArea(contour);
        if (area < CONTOUR_AREA_THRESHOLD)
            continue;

        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);

        cv::Point2f center;
        float radius;
        cv::minEnclosingCircle(hull, center, radius);

        double hullArea = cv::contourArea(hull);
        double circleArea = CV_PI * radius * radius;
        double areaRatio = (hullArea > 0) ? (hullArea / circleArea) : 0.0;

        if (areaRatio < 0.7) // Filter out non-circular shapes
            continue;

        const cv::Rect bounding_box = cv::boundingRect(hull);
        detections.push_back(BallDetection(bounding_box, areaRatio));
    }
}
