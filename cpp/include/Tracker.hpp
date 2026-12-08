#pragma once

#include "BallDetector.hpp"
#include <motcpp/trackers/bytetrack.hpp>
#include <opencv2/opencv.hpp>
#include <optional>

const int MISS_THRESHOLD = 5;

struct Track {
    int id;
    cv::Rect2f rect;

    Track(int id, const cv::Rect2f rect) : id(id), rect(rect) {}
};

class Tracker {
private:
    motcpp::trackers::ByteTrack tracker;

public:
    Tracker();

    const std::vector<Track>
    update(const std::vector<BallDetection> &detections, cv::Mat &frame);
};

Eigen::MatrixXf
detections_to_matrix(const std::vector<BallDetection> &detections);
