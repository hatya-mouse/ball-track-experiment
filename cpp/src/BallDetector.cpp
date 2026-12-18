#include "BallDetector.hpp"
#include <cmath>
#include <opencv2/opencv.hpp>

void BallDetector::detect(const cv::Mat &frame,
                          std::vector<BallDetection> &detections) {
    cv::Mat masked_frame = ball_mask(frame);
    detections = detect_overlapping_balls(masked_frame, 15.0f);
}

cv::Mat BallDetector::ball_mask(const cv::Mat &frame, float min_area) {
    cv::Mat blurred, hsv;
    cv::GaussianBlur(frame, blurred, cv::Size(7, 7), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

    // Create a color mask based on the configured color range
    cv::Mat color_mask;
    cv::inRange(hsv, ball.lower_color, ball.upper_color, color_mask);

    // Clean tiny noise in the color mask
    cv::morphologyEx(
        color_mask, color_mask, cv::MORPH_OPEN,
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5)));

    // Crate a glare mask based on the specular glare color range
    cv::Mat specular_mask, white_mask, bright_mask;
    cv::inRange(hsv, specular_lower, specular_upper, specular_mask);
    cv::inRange(hsv, cv::Scalar(0, 0, 255), cv::Scalar(0, 0, 255), white_mask);
    cv::bitwise_or(specular_mask, white_mask, bright_mask);

    std::vector<std::vector<cv::Point>> color_contours;
    cv::findContours(color_mask, color_contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    cv::Mat final_mask = color_mask.clone();

    for (const auto &contour : color_contours) {
        if (cv::contourArea(contour) < min_area)
            continue;

        cv::Point2f center;
        float radius = 0;
        cv::minEnclosingCircle(contour, center, radius);

        // Draw a filled circle mask for the detected ball to filter out glare
        // pixels that touch the ball
        cv::Mat ball_mask = cv::Mat::zeros(frame.size(), CV_8UC1);
        cv::circle(ball_mask, center, static_cast<int>(radius), cv::Scalar(255),
                   cv::FILLED);

        cv::Mat ball_glare_mask;
        cv::bitwise_and(bright_mask, ball_mask, ball_glare_mask);

        // Combine the ball glare mask with the final mask to include glare
        // pixels that touch the detected ball
        cv::bitwise_or(final_mask, ball_glare_mask, final_mask);
    }

    cv::erode(final_mask, final_mask, cv::Mat(), cv::Point(-1, -1), 2);
    cv::dilate(final_mask, final_mask, cv::Mat(), cv::Point(-1, -1), 2);

    return final_mask;
}

std::vector<BallDetection> detect_overlapping_balls(const cv::Mat &mask,
                                                    float min_radius) {
    std::vector<std::vector<cv::Point>> integer_contours;
    cv::findContours(mask.clone(), integer_contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    std::vector<std::vector<cv::Point2f>> contours;
    contours.reserve(integer_contours.size());
    for (const auto &integer_contour : integer_contours) {
        auto &contour = contours.emplace_back();
        contour.reserve(integer_contour.size());
        for (const auto &point : integer_contour)
            contour.emplace_back(point.x, point.y);
    }

    // Calculate the distance transform of the mask to find the centers of
    // overlapping balls
    cv::Mat distance_transform;
    cv::distanceTransform(mask, distance_transform, cv::DIST_L2, 5);

    // Find local maxima in the distance transform to identify potential ball
    // centers
    int kernel_size = static_cast<int>(min_radius * 1.5f) | 1;
    cv::Mat kernel = cv::getStructuringElement(
        cv::MORPH_ELLIPSE, cv::Size(kernel_size, kernel_size));
    cv::Mat dilated_distance;
    cv::dilate(distance_transform, dilated_distance, kernel);

    // Get the local maxima by comparing the distance transform with the dilated
    // version
    cv::Mat local_maxima = (distance_transform == dilated_distance) &
                           (distance_transform >= min_radius);

    // Extract connected components of peaks to identify overlapping balls
    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(local_maxima, labels,
                                                      stats, centroids);

    std::vector<BallDetection> overlapping_balls;
    for (int i = 1; i < num_labels; ++i) {
        float cx = static_cast<float>(centroids.at<double>(i, 0));
        float cy = static_cast<float>(centroids.at<double>(i, 1));

        if (!std::isfinite(cx) || !std::isfinite(cy))
            continue;

        int ix = static_cast<int>(std::lround(cx));
        int iy = static_cast<int>(std::lround(cy));
        if (ix < 0 || ix >= distance_transform.cols || iy < 0 ||
            iy >= distance_transform.rows)
            continue;

        float radius = distance_transform.at<float>(iy, ix);
        if (radius < min_radius)
            continue;

        const double circularity =
            calculate_circularity(contours, cx, cy, radius);
        if (circularity < 0.85 || circularity > 1.15)
            continue;

        cv::Rect2f bounding_box(cx - radius, cy - radius, 2.0f * radius,
                                2.0f * radius);
        overlapping_balls.emplace_back(bounding_box,
                                       static_cast<float>(circularity));
    }

    return overlapping_balls;
}

double
calculate_circularity(const std::vector<std::vector<cv::Point2f>> &contours,
                      float cx, float cy, float radius) {
    std::vector<cv::Point2f> local_contour;
    const float local_radius = radius * 1.5f;
    for (const auto &contour : contours) {
        for (const auto &point : contour) {
            const float dx = static_cast<float>(point.x - cx);
            const float dy = static_cast<float>(point.y - cy);
            if (dx * dx + dy * dy <= local_radius * local_radius)
                local_contour.push_back(point);
        }
    }

    if (local_contour.size() < 3)
        return 0.0;

    std::vector<cv::Point2f> hull;
    cv::convexHull(local_contour, hull);

    const double perimeter = cv::arcLength(hull, true);
    if (perimeter <= 0.0)
        return 0.0;

    return (4.0 * CV_PI * cv::contourArea(hull)) / (perimeter * perimeter);
}
