#include <opencv2/opencv.hpp>
#include "BallDetector.hpp"

void BallDetector::detect(const cv::Mat &frame, std::vector<BallDetection> &detections)
{
    cv::Mat masked_frame = ball_mask(frame);

    // Find contours in the combined mask
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(masked_frame, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    // Collect bounding boxes for detected contours
    for (const auto &contour : contours)
    {
        // Skip small contours
        double area = cv::contourArea(contour);
        if (area < CONTOUR_AREA_THRESHOLD)
            continue;

        // Calculate circularity to filter out non-circular shapes
        std::vector<cv::Point> hull;
        cv::convexHull(contour, hull);
        const double perimeter = cv::arcLength(hull, true);
        const double circularity = (4 * CV_PI * area) / (perimeter * perimeter);
        if (circularity < 0.85 || circularity > 1.15)
            continue;

        // Then calculate inertia ratio to filter out elongated shapes
        cv::Moments moments = cv::moments(contour);
        double denominator = std::sqrt(std::pow(2 * moments.mu11, 2) + std::pow(moments.mu20 - moments.mu02, 2));
        double eps = 1e-2;
        double inertia_ratio = 1.0;

        if (denominator > eps)
        {
            double cosmin = (moments.mu20 - moments.mu02) / denominator;
            double sinmin = 2 * moments.mu11 / denominator;
            double imin = 0.5 * (moments.mu20 + moments.mu02) - 0.5 * (moments.mu20 - moments.mu02) * cosmin - moments.mu11 * sinmin;
            double imax = 0.5 * (moments.mu20 + moments.mu02) + 0.5 * (moments.mu20 - moments.mu02) * cosmin + moments.mu11 * sinmin;
            inertia_ratio = imin / imax;
        }

        if (inertia_ratio < 0.1 || inertia_ratio > 10.0) // Filter out elongated shapes
            continue;

        const cv::Rect bounding_box = cv::boundingRect(hull);
        detections.push_back(BallDetection(bounding_box, circularity));
    }
}

cv::Mat BallDetector::ball_mask(const cv::Mat &frame)
{
    cv::Mat blurred, hsv;
    cv::GaussianBlur(frame, blurred, cv::Size(7, 7), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

    // Create a color mask based on the configured color range
    cv::Mat color_mask;
    cv::inRange(hsv, ball.lower_color, ball.upper_color, color_mask);

    // Clean tiny noise in the color mask
    cv::morphologyEx(color_mask, color_mask, cv::MORPH_OPEN, cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

    // Crate a glare mask based on the specular glare color range
    cv::Mat specular_mask, white_mask, bright_mask;
    cv::inRange(hsv, specular_lower, specular_upper, specular_mask);
    cv::inRange(hsv, cv::Scalar(0, 0, 255), cv::Scalar(0, 0, 255), white_mask);
    cv::bitwise_or(specular_mask, white_mask, bright_mask);

    std::vector<std::vector<cv::Point>> color_contours;
    cv::findContours(color_mask, color_contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    cv::Mat final_mask = color_mask.clone();

    for (const auto &contour : color_contours)
    {
        if (cv::contourArea(contour) < CONTOUR_AREA_THRESHOLD)
        {
            continue;
        }

        cv::Point2f center;
        float radius = 0;
        cv::minEnclosingCircle(contour, center, radius);

        // Draw a filled circle mask for the detected ball to filter out glare pixels that touch the ball
        cv::Mat ball_mask = cv::Mat::zeros(frame.size(), CV_8UC1);
        cv::circle(ball_mask, center, static_cast<int>(radius), cv::Scalar(255), cv::FILLED);

        cv::Mat ball_glare_mask;
        cv::bitwise_and(bright_mask, ball_mask, ball_glare_mask);

        // Combine the ball glare mask with the final mask to include glare pixels that touch the detected ball
        cv::bitwise_or(final_mask, ball_glare_mask, final_mask);
    }

    cv::erode(final_mask, final_mask, cv::Mat(), cv::Point(-1, -1), 2);
    cv::dilate(final_mask, final_mask, cv::Mat(), cv::Point(-1, -1), 2);

    return final_mask;
}
