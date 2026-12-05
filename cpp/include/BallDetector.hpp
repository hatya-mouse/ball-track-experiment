#include <opencv2/opencv.hpp>

const double CONTOUR_AREA_THRESHOLD = 500.0;

struct BallConfig
{
    cv::Scalar lower_color;
    cv::Scalar upper_color;

    BallConfig(const cv::Scalar &lower, const cv::Scalar &upper)
        : lower_color(lower), upper_color(upper) {}
};

struct BallDetection
{
    cv::Rect bounding_box;
    double circularity;

    BallDetection(const cv::Rect &box, const double c)
        : bounding_box(box), circularity(c) {}
};

class BallDetector
{
private:
    BallConfig ball;

public:
    BallDetector(BallConfig ball) : ball(ball) {}

    void detect(const cv::Mat &frame, std::vector<BallDetection> &detections);
};
