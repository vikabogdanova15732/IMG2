#include "components.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <queue>

cv::Mat findComponents(const cv::Mat& im, std::vector<Component>& components) {
    components.clear();
    cv::Mat labels = cv::Mat::zeros(im.size(), CV_32SC1);
    std::queue<cv::Point> q;
    cv::Point current;
    int label = 0;

    for (int i = 0; i < im.rows; i++) {
        for (int j = 0; j < im.cols; j++) {

            if (im.at<uchar>(i, j) == 255 && labels.at<int>(i, j) == 0) {
                label++;
                Component component;
                component.id = label;
                labels.at<int>(i, j) = label;
                cv::Point point(j,i);
                q.push(point);

                    while (!q.empty()) {
                        current = q.front();
                        q.pop();

                        component.area++;
                        component.pixels.push_back(current);

                        for (int k = -1; k <= 1; k++) {
                            for (int l = -1; l <= 1; l++) {

                                if (k == 0 && l == 0) {
                                    continue;
                                }

                                int ni = current.y + k;
                                int nj = current.x + l;


                                if (ni < 0 || ni >= im.rows || nj < 0 || nj >= im.cols) {
                                    continue;
                                }

                                if(im.at<uchar>(ni, nj) == 255 && labels.at<int>(ni, nj) == 0) {
                                    labels.at<int>(ni, nj) = label;
                                    q.push(cv::Point(nj, ni));
                                }

                            }
                        }

                    }
                components.push_back(component);

            }

        }
    }

    return labels;
}

void findBoundaries(const cv::Mat& labels,std::vector<Component>& components) {

    int dy[4] = {-1, 1, 0, 0};
    int dx[4] = {0, 0, -1, 1};

    for (Component& component : components) {

        component.perimeter = 0;

        for (const cv::Point& pixel : component.pixels) {

            for (int k = 0; k < 4; k++) {

                int ni = pixel.y + dy[k];
                int nj = pixel.x + dx[k];

                if (ni < 0 || ni >= labels.rows || nj < 0 || nj >= labels.cols || labels.at<int>(ni, nj) != component.id) {

                    component.perimeter++;
                }
            }
        }
    }
}

void findBoundingBoxes(std::vector<Component>& components) {

    for (Component& component : components) {

        if (component.pixels.empty()) {
            continue;
        }

        int minX = component.pixels[0].x;
        int maxX = component.pixels[0].x;
        int minY = component.pixels[0].y;
        int maxY = component.pixels[0].y;

        for (const cv::Point& pixel : component.pixels) {

            minX = std::min(minX, pixel.x);
            maxX = std::max(maxX, pixel.x);

            minY = std::min(minY, pixel.y);
            maxY = std::max(maxY, pixel.y);
        }

        int width = maxX - minX + 1;
        int height = maxY - minY + 1;
        component.boundingBox = cv::Rect(minX, minY, width, height);
    }
}
void findCentroids(std::vector<Component>& components) {

    for (Component& component : components) {

        if (component.pixels.empty() || component.area <= 0) {
            continue;
        }

        double m00 = component.area;
        double m10 = 0.0;
        double m01 = 0.0;
        for (const cv::Point& pixel : component.pixels) {

            m10 += pixel.x;
            m01 += pixel.y;
        }

        double centerX = m10 / m00;
        double centerY = m01 / m00;

        component.centroid = cv::Point2d(centerX, centerY);
    }
}

void findOrientation(std::vector<Component>& components) {

    for (Component& component : components) {

        if (component.pixels.empty()) {
            continue;
        }

        double mu20 = 0.0;
        double mu02 = 0.0;
        double mu11 = 0.0;

        for (const cv::Point& pixel : component.pixels) {

            double dx = pixel.x - component.centroid.x;
            double dy = pixel.y - component.centroid.y;

            mu20 += dx * dx;
            mu02 += dy * dy;
            mu11 += dx * dy;
        }
        if (mu20 == mu02 && mu11 == 0.0) {
            component.angle = 0.0;
        } else {
            component.angle = 0.5 * std::atan2(2.0 * mu11, mu20 - mu02);
        }
    }
}

void findRotatedBoxes(std::vector<Component>& components) {

    for (Component& component : components) {

        if (component.pixels.empty()) {
            continue;
        }

        double angle = component.angle;

        double cosA = std::cos(angle);
        double sinA = std::sin(angle);

        double minX = std::numeric_limits<double>::max();
        double maxX = std::numeric_limits<double>::lowest();

        double minY = std::numeric_limits<double>::max();
        double maxY = std::numeric_limits<double>::lowest();

        for (const cv::Point& pixel : component.pixels) {

            double dx = pixel.x - component.centroid.x;
            double dy = pixel.y - component.centroid.y;

            double rotatedX = dx * cosA + dy * sinA;
            double rotatedY = -dx * sinA + dy * cosA;

            minX = std::min(minX, rotatedX);
            maxX = std::max(maxX, rotatedX);

            minY = std::min(minY, rotatedY);
            maxY = std::max(maxY, rotatedY);
        }

        double pixelSize = std::abs(cosA) + std::abs(sinA);

        component.rotatedWidth = maxX - minX + pixelSize;
        component.rotatedHeight = maxY - minY + pixelSize;

        component.rotatedArea = component.rotatedWidth * component.rotatedHeight;

        double centerX = (minX + maxX) / 2.0;
        double centerY = (minY + maxY) / 2.0;

        component.rotatedCenter = cv::Point2d(centerX * cosA - centerY * sinA + component.centroid.x, centerX * sinA + centerY * cosA + component.centroid.y
        );
    }
}

void calculateFeatures(std::vector<Component>& components) {

    for (Component& component : components) {

        component.compactness = 0.0;
        component.rectangularity = 0.0;
        component.aspectRatio = 0.0;

        double area = component.area;
        double perimeter = component.perimeter;

        if (area <= 0 || perimeter <= 0) {
            continue;
        }

        component.compactness = (4.0 * CV_PI * area) / (perimeter * perimeter);

        double width = component.boundingBox.width;
        double height = component.boundingBox.height;

        double boxArea = width * height;

        if (component.rotatedArea > 0 && component.rotatedArea < boxArea) {

            width = component.rotatedWidth;
            height = component.rotatedHeight;
            boxArea = component.rotatedArea;
        }

        if (width <= 0 || height <= 0 || boxArea <= 0) {
            continue;
        }

        component.rectangularity = area / boxArea;

        component.aspectRatio = std::max(width, height) / std::min(width, height);
    }
}
