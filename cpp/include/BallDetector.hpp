#pragma once

#include <opencv2/opencv.hpp>

struct BallConfig {
    cv::Scalar lower_color;
    cv::Scalar upper_color;

    BallConfig(const cv::Scalar &lower, const cv::Scalar &upper)
        : lower_color(lower), upper_color(upper) {}
};

struct BallDetection {
    cv::Rect2f bounding_box;
    float circularity;

    BallDetection(const cv::Rect2f &box, float c)
        : bounding_box(box), circularity(c) {}
};

class BallDetector {
private:
    BallConfig ball;
    cv::Scalar specular_lower;
    cv::Scalar specular_upper;
    int max_detect_width;

public:
    BallDetector(BallConfig ball,
                 cv::Scalar specular_lower = cv::Scalar(100, 0, 180),
                 cv::Scalar specular_upper = cv::Scalar(130, 255, 255),
                 int max_detect_width = 640)
        : ball(ball), specular_lower(specular_lower),
          specular_upper(specular_upper), max_detect_width(max_detect_width) {}

    void detect(const cv::Mat &frame, std::vector<BallDetection> &detections);

    cv::Mat ball_mask(const cv::Mat &frame, float min_area = 350.0f);
};

std::vector<BallDetection> detect_overlapping_balls(const cv::Mat &mask,
                                                    float min_radius);

double
calculate_circularity(const std::vector<std::vector<cv::Point2f>> &contours,
                      float cx, float cy, float radius);
