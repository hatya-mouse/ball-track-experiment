#include "BallDetector.hpp"
#include <algorithm>
#include <cmath>
#include <opencv2/opencv.hpp>

void BallDetector::detect(const cv::Mat &frame,
                          std::vector<BallDetection> &detections) {
    if (frame.empty()) {
        detections.clear();
        return;
    }

    float scale = 1.0f;
    cv::Mat work_frame;
    if (max_detect_width > 0 && frame.cols > max_detect_width) {
        scale = static_cast<float>(max_detect_width) /
                static_cast<float>(frame.cols);
        const int target_h =
            std::max(1, static_cast<int>(std::lround(frame.rows * scale)));
        cv::resize(frame, work_frame, cv::Size(max_detect_width, target_h), 0,
                   0, cv::INTER_AREA);
    } else {
        work_frame = frame;
    }

    cv::Mat masked_frame = ball_mask(work_frame);
    detections = detect_overlapping_balls(masked_frame, 12.0f);

    if (scale < 1.0f) {
        const float inv_scale = 1.0f / scale;
        for (auto &det : detections) {
            det.bounding_box.x *= inv_scale;
            det.bounding_box.y *= inv_scale;
            det.bounding_box.width *= inv_scale;
            det.bounding_box.height *= inv_scale;
        }
    }
}

cv::Mat BallDetector::ball_mask(const cv::Mat &frame, float min_area) {
    cv::Mat blurred, hsv;
    cv::GaussianBlur(frame, blurred, cv::Size(5, 5), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

    // Create a color mask based on the configured color range
    cv::Mat color_mask;
    cv::inRange(hsv, ball.lower_color, ball.upper_color, color_mask);

    // Clean tiny noise in the color mask
    static const cv::Mat morph_kernel =
        cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::morphologyEx(color_mask, color_mask, cv::MORPH_OPEN, morph_kernel);

    // Create a glare mask based on specular highlights and low-saturation white
    cv::Mat specular_mask, white_mask, bright_mask;
    cv::inRange(hsv, specular_lower, specular_upper, specular_mask);
    cv::inRange(hsv, cv::Scalar(0, 0, 190), cv::Scalar(180, 60, 255),
                white_mask);
    cv::bitwise_or(specular_mask, white_mask, bright_mask);

    std::vector<std::vector<cv::Point>> color_contours;
    cv::findContours(color_mask, color_contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);

    cv::Mat final_mask = color_mask.clone();
    const cv::Rect image_bounds(0, 0, frame.cols, frame.rows);

    for (const auto &contour : color_contours) {
        if (cv::contourArea(contour) < min_area)
            continue;

        cv::Point2f center;
        float radius = 0.0f;
        cv::minEnclosingCircle(contour, center, radius);

        const int ir = static_cast<int>(std::ceil(radius));
        const int icx = static_cast<int>(std::lround(center.x));
        const int icy = static_cast<int>(std::lround(center.y));
        const cv::Rect roi =
            cv::Rect(icx - ir, icy - ir, 2 * ir + 1, 2 * ir + 1) & image_bounds;
        if (roi.empty())
            continue;

        // Operate only inside the contour's ROI instead of full-frame masks
        cv::Mat roi_circle = cv::Mat::zeros(roi.size(), CV_8UC1);
        cv::circle(roi_circle, cv::Point(icx - roi.x, icy - roi.y), ir,
                   cv::Scalar(255), cv::FILLED);

        cv::Mat roi_glare;
        cv::bitwise_and(bright_mask(roi), roi_circle, roi_glare);
        cv::bitwise_or(final_mask(roi), roi_glare, final_mask(roi));
    }

    // Close small edge gaps caused by glare, then fill any enclosed interior
    // holes so distanceTransform does not shatter a single ball into sub-peaks
    cv::morphologyEx(final_mask, final_mask, cv::MORPH_CLOSE, morph_kernel);

    std::vector<std::vector<cv::Point>> filled_contours;
    cv::findContours(final_mask, filled_contours, cv::RETR_EXTERNAL,
                     cv::CHAIN_APPROX_SIMPLE);
    cv::Mat hole_filled = cv::Mat::zeros(final_mask.size(), CV_8UC1);
    for (size_t i = 0; i < filled_contours.size(); ++i) {
        if (cv::contourArea(filled_contours[i]) >= min_area) {
            cv::drawContours(hole_filled, filled_contours, static_cast<int>(i),
                             cv::Scalar(255), cv::FILLED);
        }
    }

    cv::morphologyEx(hole_filled, hole_filled, cv::MORPH_OPEN, morph_kernel);

    return hole_filled;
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
            contour.emplace_back(static_cast<float>(point.x),
                                 static_cast<float>(point.y));
    }

    // Calculate the distance transform of the mask to find the centers of
    // overlapping balls
    cv::Mat distance_transform;
    cv::distanceTransform(mask, distance_transform, cv::DIST_L2, 5);

    // Use a fast separable rectangular kernel to find local peaks, then
    // suppress duplicate/shoulder peaks with radius-aware Euclidean circle NMS
    static const cv::Mat peak_kernel =
        cv::getStructuringElement(cv::MORPH_RECT, cv::Size(7, 7));
    cv::Mat dilated_distance;
    cv::dilate(distance_transform, dilated_distance, peak_kernel);

    cv::Mat local_maxima = (distance_transform == dilated_distance) &
                           (distance_transform >= min_radius);

    cv::Mat labels, stats, centroids;
    int num_labels = cv::connectedComponentsWithStats(local_maxima, labels,
                                                      stats, centroids);

    struct PeakCandidate {
        float cx;
        float cy;
        float radius;
        float circularity;
    };

    std::vector<PeakCandidate> candidates;
    candidates.reserve(std::max(0, num_labels - 1));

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

        candidates.push_back(
            {cx, cy, radius, static_cast<float>(circularity)});
    }

    // Radius-aware circle NMS: keep strongest (largest-radius) peaks first and
    // suppress duplicate plateau peaks / spurious shoulder sub-peaks
    std::sort(candidates.begin(), candidates.end(),
              [](const PeakCandidate &a, const PeakCandidate &b) {
                  return a.radius > b.radius;
              });

    std::vector<PeakCandidate> kept;
    kept.reserve(candidates.size());
    constexpr float nms_center_ratio = 0.9f;
    for (const auto &cand : candidates) {
        bool suppressed = false;
        for (const auto &prev : kept) {
            const float dx = cand.cx - prev.cx;
            const float dy = cand.cy - prev.cy;
            const float min_dist =
                nms_center_ratio * std::max(cand.radius, prev.radius);
            if (dx * dx + dy * dy < min_dist * min_dist) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed)
            kept.push_back(cand);
    }

    std::vector<BallDetection> overlapping_balls;
    overlapping_balls.reserve(kept.size());
    for (const auto &cand : kept) {
        cv::Rect2f bounding_box(cand.cx - cand.radius, cand.cy - cand.radius,
                                2.0f * cand.radius, 2.0f * cand.radius);
        overlapping_balls.emplace_back(bounding_box, cand.circularity);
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
