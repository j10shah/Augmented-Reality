/*
 * Name: Jay Shah
 * Date: 03/11/2026
 * Purpose: Task 7 - Detect robust features using Harris Corner
 *          detection and display them in real-time video.
 * Compile: g++ src/harris_features.cpp -o src/harris_features `pkg-config --cflags --libs opencv4`
 * Run: ./src/harris_features
 */

#include <opencv2/opencv.hpp>
#include <iostream>

int main() { // Open the default camera 

    cv::VideoCapture cap(0);

    if(!cap.isOpened()){ // Check if the camera opened successfully
        std::cerr<<"Cannot open camera"<<std::endl;
        return -1;
    }

    cv::Mat frame, gray, harrisResponse;

    while(true){ // Capture each frame from the camera

        cap >> frame;
        if(frame.empty()) break; // If the frame is empty, break the loop

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

        cv::cornerHarris(
            gray,
            harrisResponse,
            2,      // neighborhood size
            3,      // Sobel kernel size
            0.04    // Harris detector free parameter
        );

        cv::Mat normalized; 
        cv::normalize( // Normalize the Harris response for better visualization
            harrisResponse,
            normalized,
            0,
            255,
            cv::NORM_MINMAX,
            CV_32FC1
        );

        for(int y = 0; y < normalized.rows; y++){ // Iterate through each pixel in the normalized Harris response
            for(int x = 0; x < normalized.cols; x++){ // If the response value is above a certain threshold, consider it a corner and draw a circle on the original frame

                if((int)normalized.at<float>(y,x) > 180){ // Threshold for corner detection, can be adjusted based on the video feed and lighting conditions

                    cv::circle(
                        frame,
                        cv::Point(x,y),
                        3,
                        cv::Scalar(0,0,255),
                        -1
                    );
                }
            }
        }

        cv::imshow("Harris Features", frame); // Display the frame with detected corners

        char key = cv::waitKey(30);
        if(key == 27) break; // ESC to quit
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}