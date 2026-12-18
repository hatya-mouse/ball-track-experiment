#include "Tracker.hpp"
#include "BallDetector.hpp"
#include "utils.hpp"
#include <algorithm>
#include <cmath>
#include <motcpp/trackers/bytetrack.hpp>
#include <opencv2/opencv.hpp>
#include <optional>

Tracker::Tracker() : tracker(motcpp::trackers::ByteTrack()) {}

const std::vector<Track>
Tracker::update(const std::vector<BallDetection> &detections, cv::Mat &frame) {
    // Convert the detections to a matrix format for processing
    // Row: [x1, y1, x2, y2, confidence, class_id]
    Eigen::MatrixXf detection_matrix = detections_to_matrix(detections);

    // Update the tracker with the new detections
    // Row: [x1, y1, x2, y2, track_id, conf, class_id, det_idx]
    Eigen::MatrixXf track_matrix = tracker.update(detection_matrix, frame);

    std::vector<Track> tracks;
    tracks.reserve(track_matrix.rows());

    for (int i = 0; i < track_matrix.rows(); ++i) {
        int id = static_cast<int>(track_matrix(i, 4));
        cv::Rect2f rect(track_matrix(i, 0), track_matrix(i, 1),
                        track_matrix(i, 2) - track_matrix(i, 0),
                        track_matrix(i, 3) - track_matrix(i, 1));
        tracks.emplace_back(id, rect);
    }

    return tracks;
}

Eigen::MatrixXf
detections_to_matrix(const std::vector<BallDetection> &detections) {
    Eigen::MatrixXf matrix(detections.size(), 6);

    for (size_t i = 0; i < detections.size(); ++i) {
        const auto &detection = detections[i];
        const float confidence =
            std::clamp(1.0f - std::abs(1.0f - detection.circularity), 0.0f,
                       1.0f);
        matrix(i, 0) = detection.bounding_box.x;
        matrix(i, 1) = detection.bounding_box.y;
        matrix(i, 2) = detection.bounding_box.x + detection.bounding_box.width;
        matrix(i, 3) = detection.bounding_box.y + detection.bounding_box.height;
        matrix(i, 4) = confidence;
        matrix(i, 5) = 0;
    }

    return matrix;
}
