#pragma once

#include <opencv2/opencv.hpp>
#include <vector>
#include "component.h"

void classifyBuildings(std::vector<Component>& components);

cv::Mat drawBuildings(const cv::Mat& image,const std::vector<Component>& components);

std::vector<Component> processMask(const cv::Mat& mask);

void mergeBuildings(std::vector<Component>& buildings, const std::vector<Component>& candidates);

cv::Mat roofMask(const cv::Mat& image, int mode);

double shadowFraction(const Component& component, const cv::Mat& mask, const cv::Mat& vChannel);

std::vector<Component> detectBuildings(const cv::Mat& image);