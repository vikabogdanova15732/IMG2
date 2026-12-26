#pragma once

#include <opencv2/opencv.hpp>

cv::Mat erosion(const cv::Mat& im, int yadroSize);

cv::Mat dilat(const cv::Mat& im, int yadroSize);

cv::Mat opening(const cv::Mat& im, int yadroSize);

cv::Mat closing(const cv::Mat& im, int yadroSize);
