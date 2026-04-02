/*
Name: Jay
Date: March 8, 2026
File: detect_corners.cpp

Purpose:
Detect a checkerboard calibration target, allow the user to select calibration
images, and compute the intrinsic camera calibration using OpenCV.
The program saves detected corner sets when the user presses 's', runs camera
calibration when the user presses 'c', and allows writing the calibration
parameters to a file when the user presses 'w'.
Compile:
g++ src/detect_corners.cpp -o src/detect_corners `pkg-config --

Run:
./src/detect_corners
*/

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>

int main() { // Open the default camera

    cv::VideoCapture cap(0);

    if(!cap.isOpened()){ // Check if the camera opened successfully
        std::cout << "Could not open camera\n";
        return -1;
    }

    cv::Size patternSize(7,7); // 8x8 squares → 7x7 internal corners

    std::vector<cv::Vec3f> point_set; // 3D points in the chessboard coordinate space
    std::vector<std::vector<cv::Vec3f>> point_list;
    std::vector<std::vector<cv::Point2f>> corner_list;

    std::vector<cv::Point2f> corners; // Detected 2D corner positions in the image
    std::vector<cv::Point2f> last_corners;

    bool found = false;
    bool last_found = false;

    cv::Mat frame, gray;

    cv::Mat camera_matrix = (cv::Mat_<double>(3,3) <<
        1,0,320,
        0,1,240,
        0,0,1);

    std::vector<double> distortion_coefficients(5,0);

    std::vector<cv::Mat> rotations;
    std::vector<cv::Mat> translations;

    std::cout<<"Press 's' to save a calibration frame\n"; // Instructions for the user on how to interact with the program
    std::cout<<"Press 'c' to calibrate the camera\n";
    std::cout<<"Press 'w' to write calibration to file\n";
    std::cout<<"Press ESC to quit\n";

    while(true){ // Main loop to capture video frames and process them

        cap >> frame;
        if(frame.empty()) break;

        cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY); // Convert the captured frame to grayscale for corner detection

        found = cv::findChessboardCorners( // Detect the chessboard corners in the grayscale image
            gray,
            patternSize,
            corners,
            cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE
        );

        if(found){ // If corners are found, refine their positions to subpixel accuracy

            cv::cornerSubPix( // Refine corner positions to subpixel accuracy
                gray,
                corners,
                cv::Size(11,11),
                cv::Size(-1,-1),
                cv::TermCriteria(
                    cv::TermCriteria::EPS + cv::TermCriteria::COUNT,
                    30,
                    0.1
                )
            );

            last_corners = corners;
            last_found = true;
        }

        cv::drawChessboardCorners(frame, patternSize, corners, found); // Draw the detected corners on the original frame for visualization

        cv::imshow("Calibration", frame);

        char key = cv::waitKey(30);

        if(key=='s'){ // If the user presses 's', save the detected corners and corresponding 3D points for calibration

            if(last_found){ // Only save if valid corners were detected in the last frame

                corner_list.push_back(last_corners);

                point_set.clear();

                for(int i=0;i<patternSize.height;i++){ // Generate the corresponding 3D points for the detected corners, assuming the chessboard is on the XY plane with Z=0
                    for(int j=0;j<patternSize.width;j++){ // The origin is at the top-left corner, with X increasing to the right and Y increasing downwards
                        point_set.push_back(cv::Vec3f(j,-i,0));
                    }
                }

                point_list.push_back(point_set); // Save the 3D points corresponding to the detected corners for this calibration image

                std::cout<<"Saved calibration image "
                         <<corner_list.size()<<std::endl;
            }
            else{ // If no valid corners were detected, inform the user
                std::cout<<"No valid corners detected\n";
            }
        }

        if(key=='c'){ // If the user presses 'c', run camera calibration using the saved corner sets and corresponding 3D points

            if(corner_list.size()<5){ // Require at least 5 calibration images for a reliable calibration
                std::cout<<"Need at least 5 calibration images\n";
                continue;
            }

            std::cout<<"\nRunning calibration...\n";

            std::cout<<"Camera Matrix BEFORE:\n"<<camera_matrix<<"\n";

            double error = cv::calibrateCamera( // Run camera calibration using the saved 3D points and detected corners, and update the camera matrix and distortion coefficients
                point_list,
                corner_list,
                frame.size(),
                camera_matrix,
                distortion_coefficients,
                rotations,
                translations,
                cv::CALIB_FIX_ASPECT_RATIO
            );

            std::cout<<"\nCamera Matrix AFTER:\n"<<camera_matrix<<"\n";

            std::cout<<"\nDistortion Coefficients:\n"; // Print the computed distortion coefficients to the console
            for(double d : distortion_coefficients)
                std::cout<<d<<" ";
            std::cout<<"\n";

            std::cout<<"\nReprojection Error: "<<error<<"\n\n";
        }

        if(key=='w'){ // If the user presses 'w', write the computed camera matrix and distortion coefficients to a file for later use

            cv::FileStorage fs("data/calibration.yml", // Open a file storage for writing the calibration parameters
                               cv::FileStorage::WRITE);

            fs<<"camera_matrix"<<camera_matrix;
            fs<<"distortion_coefficients"<<distortion_coefficients;

            fs.release();

            std::cout<<"Calibration written to data/calibration.yml\n";
        }

        if(key==27) break; // If the user presses ESC, exit the loop and end the program
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}
