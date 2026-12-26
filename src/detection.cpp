#include "detection.h"
#include "components.h"
#include "morphology.h"
#include <algorithm>
#include <cmath>
#include <string>

void classifyBuildings(std::vector<Component>& components) {

const int minArea = 660;
const int maxArea = 14500;

const double minCompactness = 0.16;
const double minRectangularity = 0.54;
const double maxAspectRatio = 3.7;
const double minSide = 18.0;

    for (Component& component : components) {

        double width = component.boundingBox.width;
        double height = component.boundingBox.height;

        double boxArea = width * height;

        if (component.rotatedArea > 0 && component.rotatedArea < boxArea) {

            width = component.rotatedWidth;
            height = component.rotatedHeight;
        }

        bool areaCondition = component.area >= minArea && component.area <= maxArea;

        bool compactnessCondition = component.compactness >= minCompactness;

        bool rectangularityCondition = component.rectangularity >= minRectangularity;

        bool aspectRatioCondition = component.aspectRatio >= 1.0 && component.aspectRatio <= maxAspectRatio;

        bool sizeCondition = std::min(width, height) >= minSide;

        component.isBuilding = areaCondition && compactnessCondition && rectangularityCondition && aspectRatioCondition && sizeCondition;
    }
}

cv::Mat drawBuildings(const cv::Mat& image, const std::vector<Component>& components) {

    cv::Mat result = image.clone();

    int count = 0;

    cv::Scalar green(0, 255, 0);
    cv::Scalar black(0, 0, 0);
    cv::Scalar white(255, 255, 255);

    for (const Component& component : components) {

        if (!component.isBuilding) {
            continue;
        }

        count++;

        double boxArea = static_cast<double>(component.boundingBox.width) * component.boundingBox.height;

        if (component.rotatedArea > 0 && component.rotatedArea < boxArea) {

            cv::Point2f center(static_cast<float>(component.rotatedCenter.x), static_cast<float>(component.rotatedCenter.y));

            cv::Size2f size(static_cast<float>(component.rotatedWidth), static_cast<float>(component.rotatedHeight));

            float angleDegrees = static_cast<float>(component.angle * 180.0 / CV_PI);

            cv::RotatedRect box(center, size, angleDegrees);

            cv::Point2f vertices[4];
            box.points(vertices);

            for (int i = 0; i < 4; i++) {

                cv::line(result, vertices[i], vertices[(i + 1) % 4], green, 2, cv::LINE_AA);
            }

        } else {

            cv::rectangle(result, component.boundingBox, green, 2);
        }

        cv::Point textPosition(static_cast<int>(component.centroid.x), static_cast<int>(component.centroid.y));

        std::string number = std::to_string(count);

        cv::putText(result, number, textPosition, cv::FONT_HERSHEY_SIMPLEX, 0.65, black, 4, cv::LINE_AA);

        cv::putText(result, number, textPosition,cv::FONT_HERSHEY_SIMPLEX, 0.65, white, 2, cv::LINE_AA);
    }

    std::string text = std::to_string(count);

    cv::rectangle(result, cv::Point(10, 10), cv::Point(280, 55), black, cv::FILLED);

    cv::putText(result, text, cv::Point(20, 42), cv::FONT_HERSHEY_SIMPLEX, 0.8, green, 2, cv::LINE_AA);

    std::cout << count << "\n";

    return result;
}


std::vector<Component> processMask(const cv::Mat& mask) {

    std::vector<Component> components;

    cv::Mat labels = findComponents(mask, components);

    findBoundaries(labels, components);

    findBoundingBoxes(components);

    findCentroids(components);

    findOrientation(components);

    findRotatedBoxes(components);

    calculateFeatures(components);

    classifyBuildings(components);

    return components;
}

void mergeBuildings(std::vector<Component>& buildings, const std::vector<Component>& candidates) {

    for (const Component& candidate : candidates) {

        if (!candidate.isBuilding) {
            continue;
        }

        bool duplicate = false;

        for (const Component& building : buildings) {

            cv::Rect intersection = candidate.boundingBox & building.boundingBox;

            double intersectionArea = intersection.area();

            double minArea = std::min( candidate.boundingBox.area(), building.boundingBox.area());

            if (minArea > 0) {

                double overlap = intersectionArea / minArea;

                if (overlap > 0.5) {
                    duplicate = true;
                    break;
                }
            }
        }

        if (!duplicate) {
            buildings.push_back(candidate);
        }
    }
}

cv::Mat roofMask(const cv::Mat& image, int mode) {

    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

    std::vector<cv::Mat> channels;
    cv::split(hsv, channels);

    cv::Mat res = cv::Mat::zeros(image.size(), CV_8UC1);

    for (int i = 0; i < image.rows; i++) {
        for (int j = 0; j < image.cols; j++) {

            int h = channels[0].at<uchar>(i, j);
            int s = channels[1].at<uchar>(i, j);
            int v = channels[2].at<uchar>(i, j);

            bool roof = s <= 32 || h < 24 || h >= 85;

            bool condition = false;

            if (mode == 0) {
                condition = roof && v >= 48 && v <= 147;
            }
            else if (mode == 1) {
                condition = (h <= 20 || h >= 167) && s >= 42 && v >= 65;
            }
            else if (mode == 2) {
                condition = roof && v >= 80 && v <= 166;
            }
            else if (mode == 3) {
                condition = h >= 85 && h <= 128 && s < 110 && v >= 42 && v <= 150;
            }
            else if (mode == 4) {
                condition = (s < 60 || h >= 85) && v >= 165;
            }
            else if (mode == 5) {
                condition = roof && v >= 43 && v <= 107;
            }
            else if (mode == 6) {
                condition = roof && v >= 40 && v <= 183;
            }
            else if (mode == 7) {
                condition = roof && v >= 53 && v <= 128;
            }
            else if (mode == 8) {
                condition = roof && v >= 34 && v <= 153;
            }
            else if (mode == 9) {
                condition = roof && v >= 60 && v <= 200;
            }

            if (condition) {
                res.at<uchar>(i, j) = 255;
            }
        }
    }

    return res;
}

double shadowFraction(const Component& component, const cv::Mat& mask, const cv::Mat& vChannel) {

    int total = 0;
    int shadow = 0;

    for (const cv::Point& pixel : component.pixels) {

        int ni = pixel.y - 12;
        int nj = pixel.x;

        if (ni < 0) {
            continue;
        }

        if (mask.at<uchar>(ni, nj) != 0) {
            continue;
        }

        total++;

        int outside = vChannel.at<uchar>(ni, nj);

        int inside = vChannel.at<uchar>(pixel.y, pixel.x);

        if (outside < 55 && outside + 26 < inside) {
            shadow++;
        }
    }

    return static_cast<double>(shadow) / std::max(1, total);
}

std::vector<Component> detectBuildings(const cv::Mat& image) {

    std::vector<Component> buildings;
    std::vector<Component> candidates;

    cv::Mat hsv;
    cv::cvtColor(image, hsv, cv::COLOR_BGR2HSV);

    std::vector<cv::Mat> channels;
    cv::split(hsv, channels);

    for (int mode = 0; mode < 10; mode++) {

        cv::Mat mask = roofMask(image, mode);

        cv::Mat opened = opening(mask, 5);

        cv::Mat closed = closing(opened, 5);

        std::vector<Component> components = processMask(closed);

        for (Component& component : components) {

            if (!component.isBuilding) {
                continue;
            }

            double shadow = shadowFraction(component, mask, channels[2]);

            if (shadow < 0.20) {
                continue;
            }

            component.score = std::sqrt(component.area) * (component.rectangularity + 0.5 * component.compactness + 0.6 * shadow);

            candidates.push_back(component);
        }
    }

    std::sort(candidates.begin(), candidates.end(),
        [](const Component& a, const Component& b) {
            return a.score > b.score;
        });

    mergeBuildings(buildings, candidates);

    return buildings;
}
