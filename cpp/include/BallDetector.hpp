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
    cv::Scalar specular_lower;
    cv::Scalar specular_upper;

public:
    BallDetector(BallConfig ball, cv::Scalar specular_lower = cv::Scalar(100, 0, 180), cv::Scalar specular_upper = cv::Scalar(130, 255, 255))
        : ball(ball), specular_lower(specular_lower), specular_upper(specular_upper) {}

    void detect(const cv::Mat &frame, std::vector<BallDetection> &detections);

    cv::Mat ball_mask(const cv::Mat &frame);
};
