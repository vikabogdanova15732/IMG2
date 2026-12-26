#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

#include "component.h"
#include "detection.h"

int main() {

    cv::Mat image = cv::imread("test4.png");

    if (image.empty()) {
        std::cout << "noo\n";
        return 1;
    }

    std::vector<Component> buildings = detectBuildings(image);

    cv::Mat result = drawBuildings(image, buildings);

    cv::imwrite("result_buildings.png", result);

    cv::imshow("Buildin", result);

    cv::waitKey(0);
    cv::destroyAllWindows();

    return 0;
}