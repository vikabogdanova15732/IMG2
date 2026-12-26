#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include "component.h"

cv::Mat findComponents(const cv::Mat& im, std::vector<Component>& components);

void findBoundaries(const cv::Mat& labels, std::vector<Component>& components);

void findBoundingBoxes(std::vector<Component>& components);

void findCentroids(std::vector<Component>& components);

void findOrientation(std::vector<Component>& components);

void findRotatedBoxes(std::vector<Component>& components);

void calculateFeatures(std::vector<Component>& components);
