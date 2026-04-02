/*
 * Name: Jay Shah
 * Date: 03/10/2026
 * Purpose: Task 5 - Project 3D axes onto the chessboard target
 * using camera pose estimated from solvePnP.
 * Compile: g++ src/camera_axes.cpp -o src/camera_axes `pkg-config --cflags --libs opencv4`
 * Run: ./src/camera_axes
 */

#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <vector>

int main() { // Load camera calibration parameters

    cv::Mat cameraMatrix, distCoeffs; // Camera intrinsic parameters and distortion coefficients
    cv::FileStorage fs("data/calibration.yml", cv::FileStorage::READ);

    if (!fs.isOpened()) { // Check if the calibration file was opened successfully
        std::cerr << "Failed to open calibration file." << std::endl;
        return -1;
    }

    fs["camera_matrix"] >> cameraMatrix; // Read camera matrix and distortion coefficients from the file
    fs["dist_coeffs"] >> distCoeffs; // Read camera matrix and distortion coefficients from the file
    fs.release();

    std::cout << "Camera Matrix:\n" << cameraMatrix << std::endl;
    std::cout << "Distortion Coefficients:\n" << distCoeffs << std::endl;


    cv::VideoCapture cap(0);

    if (!cap.isOpened()) { // Check if the camera was opened successfully
        std::cerr << "Cannot open camera." << std::endl;
        return -1;
    }

    cv::Size boardSize(7,7); // Chessboard pattern size (number of inner corners per chessboard row and column)
    float squareSize = 1.0f;

    std::vector<cv::Point3f> objectPoints;

    for(int i = 0; i < boardSize.height; i++) { // Generate 3D object points for the chessboard corners
        for(int j = 0; j < boardSize.width; j++) { // The chessboard is assumed to be on the XY plane with Z=0, and the origin at the top-left corner
            objectPoints.push_back(
                cv::Point3f(j * squareSize, -i * squareSize, 0)
            );
        }
    }

    cv::Mat frame;

    while(true) { // Capture video frames and process them

        cap >> frame;
        if(frame.empty()) break; // Check if the frame was captured successfully

        std::vector<cv::Point2f> imagePoints;

        bool found = cv::findChessboardCorners( // Detect chessboard corners in the captured frame
            frame,
            boardSize,
            imagePoints,
            cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE
        );

        if(found) { // If the chessboard corners are found, draw them and estimate the camera pose

            cv::drawChessboardCorners(frame, boardSize, imagePoints, found);

            cv::Mat rvec, tvec;

            bool solved = cv::solvePnP( // Estimate the camera pose (rotation and translation vectors) using solvePnP
                objectPoints,
                imagePoints,
                cameraMatrix,
                distCoeffs,
                rvec,
                tvec
            );

            if(solved) { // If pose estimation is successful, project the 3D axes onto the image plane

                std::vector<cv::Point3f> axisPoints;

                axisPoints.push_back(cv::Point3f(0,0,0));                   // origin
                axisPoints.push_back(cv::Point3f(3*squareSize,0,0));        // X axis
                axisPoints.push_back(cv::Point3f(0,3*squareSize,0));        // Y axis
                axisPoints.push_back(cv::Point3f(0,0,-3*squareSize));       // Z axis

                std::vector<cv::Point2f> projectedPoints;

                cv::projectPoints(
                    axisPoints,
                    rvec,
                    tvec,
                    cameraMatrix,
                    distCoeffs,
                    projectedPoints
                );

                cv::line(frame, projectedPoints[0], projectedPoints[1],
                         cv::Scalar(0,0,255), 3);   // X axis (Red)

                cv::line(frame, projectedPoints[0], projectedPoints[2],
                         cv::Scalar(0,255,0), 3);   // Y axis (Green)

                cv::line(frame, projectedPoints[0], projectedPoints[3],
                         cv::Scalar(255,0,0), 3);   // Z axis (Blue)

            }
        }

        cv::imshow("Projected 3D Axes", frame);

        char key = cv::waitKey(30);

        if(key == 27) break; // ESC to quit
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}