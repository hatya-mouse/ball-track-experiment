#include "Tracker.hpp"
#include "hungarian.hpp"
#include "utils.hpp"
#include <opencv2/opencv.hpp>
#include <optional>

using CostMatrix = std::vector<std::vector<double>>;

constexpr double INF = 1e9;

cv::Point2f Track::predict() { return center(rect) + velocity; }

void Track::update(const cv::Rect2f &new_rect) {
    velocity = center(new_rect) - center(rect);
    rect = new_rect;
}

const std::vector<Track> &
Tracker::update(const std::vector<cv::Rect2f> &detections) {
    // If there are no existing tracks, create new tracks for each detection
    if (tracks.empty()) {
        for (const auto &detection : detections) {
            Track new_track(create_id(), detection);
            tracks.emplace_back(new_track);
        }
        return tracks;
    }

    // Predict the position of the ball using the Kalman filter
    std::vector<cv::Point2f> predictions;
    for (Track &track : tracks) {
        cv::Point2f predicted = track.predict();
        predictions.push_back(predicted);
    }

    // Calculate the cost matrix based on the predicted positions and the actual
    // detections
    CostMatrix costs(predictions.size(),
                     std::vector<double>(detections.size(), INF));
    for (size_t i = 0; i < predictions.size(); ++i) {
        for (size_t j = 0; j < detections.size(); ++j) {
            costs[i][j] = cv::norm(predictions[i] - center(detections[j]));
        }
    }

    // Perform the Hungarian algorithm
    std::vector<int> assignments = hungarian(costs);
    std::vector<bool> assigned(detections.size(), false);

    // Update the tracks based on the assignment
    for (size_t i = 0; i < tracks.size(); ++i) {
        Track &track = tracks[i];

        if (i >= assignments.size())
            continue;

        int j = assignments[i];
        if (j >= 0 && j < static_cast<int>(detections.size())) {
            assigned[j] = true;
            ++track.hits;
            track.missed = 0;
            track.update(detections[j]);
        } else {
            ++track.missed;
            track.update(track.rect + (predictions[i] - center(track.rect)));
        }
    }

    // Add new tracks for unassigned detections
    for (size_t j = 0; j < detections.size(); ++j) {
        if (!assigned[j]) {
            Track new_track(create_id(), detections[j]);
            tracks.emplace_back(new_track);
        }
    }

    /// Remove missed tracks that have not been detected for a certain number of
    /// frames
    tracks.erase(std::remove_if(tracks.begin(), tracks.end(),
                                [](const Track &track) {
                                    return track.missed > MISS_THRESHOLD;
                                }),
                 tracks.end());

    return tracks;
}
