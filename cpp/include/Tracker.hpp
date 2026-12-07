#pragma once

#include "BallDetector.hpp"
#include <opencv2/opencv.hpp>
#include <optional>

const int MISS_THRESHOLD = 5;

struct Track {
    int id;

    cv::Rect2f rect;
    cv::Point2f velocity = cv::Point2f(0, 0);

    int missed = 0;
    int hits = 0;

    cv::Point2f predict();
    void update(const cv::Rect2f &new_rect);

    Track(int id, const cv::Rect2f &initial_rect)
        : id(id), rect(initial_rect) {}
};

class Tracker {
private:
    std::vector<Track> tracks;

    int create_id() { return tracks.empty() ? 0 : tracks.back().id + 1; }

public:
    Tracker() {}

    const std::vector<Track> &update(const std::vector<cv::Rect2f> &detections);
};
