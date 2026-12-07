#include <opencv2/opencv.hpp>

cv::Point2f center(const cv::Rect2f &r) {
    return {r.x + r.width * 0.5f, r.y + r.height * 0.5f};
}
