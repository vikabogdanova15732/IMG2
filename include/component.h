#pragma once

#include <opencv2/opencv.hpp>
#include <vector>

struct Component {
    int id;
    int area = 0;
    int perimeter = 0;
    std::vector<cv::Point> pixels;
    cv::Rect boundingBox;
    cv::Point2d centroid;
    double angle = 0.0;
    double rotatedWidth = 0.0;
    double rotatedHeight = 0.0;
    double rotatedArea = 0.0;
    cv::Point2d rotatedCenter;
    double compactness = 0.0;
    double rectangularity = 0.0;
    double aspectRatio = 0.0;
    bool isBuilding = false;
    double score = 0.0;
};
