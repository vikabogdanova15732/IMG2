#include "morphology.h"
#include <algorithm>
#include <vector>

cv::Mat erosion(const cv::Mat& im, int yadroSize) {
    std::vector<int> values;
    int radius = yadroSize / 2;
    cv::Mat res = im.clone();


    for (int i = radius; i < im.rows - radius; i++) {
        for (int j = radius; j < im.cols - radius; j++) {
            values.clear();
            for (int k = -radius; k <= radius; k++) {
                for(int l = -radius; l <= radius; l++) {

                    int pixel = im.at<uchar>(i + k, j + l);
                    values.push_back(pixel);

                }
            }
            int minValue = *std::min_element(values.begin(), values.end());
            res.at<uchar>(i, j) = minValue;

        }
    }
    return res;
}

cv::Mat dilat(const cv::Mat& im, int yadroSize) {
    std::vector<int> values;
    int radius = yadroSize / 2;
    cv::Mat res = im.clone();


    for (int i = radius; i < im.rows - radius; i++) {
        for (int j = radius; j < im.cols - radius; j++) {
            values.clear();
            for (int k = -radius; k <= radius; k++) {
                for(int l = -radius; l <= radius; l++) {

                    int pixel = im.at<uchar>(i + k, j + l);
                    values.push_back(pixel);

                }
            }
            int maxV = *std::max_element(values.begin(), values.end());
            res.at<uchar>(i, j) = maxV;

        }
    }
    return res;
}

cv::Mat opening(const cv::Mat& im, int yadroSize) {
    cv::Mat res = dilat(erosion(im, yadroSize), yadroSize);
    return res;
}

cv::Mat closing(const cv::Mat& im, int yadroSize) {
    cv::Mat res = erosion(dilat(im, yadroSize), yadroSize);
    return res;
}
