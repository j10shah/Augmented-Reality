/*
 * Name: Jay Shah
 * Date: 03/08/2026
 * Purpose: Task 4 - Calculate the current position of the
 *          camera relative to a chessboard target using
 *          previously saved camera calibration parameters.
 * Compile: g++ src/camera_pose.cpp -o src/camera_pose `pkg-config --cflags --libs opencv4`
 * Run: ./src/camera_pose
*/

#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <vector>

int main() {
    cv::Mat cameraMatrix, distCoeffs; // Load camera calibration parameters from file
    cv::FileStorage fs("data/calibration.yml", cv::FileStorage::READ);
    if (!fs.isOpened()) { // Check if the calibration file was opened successfully
        std::cerr << "Failed to open calibration file." << std::endl;
        return -1;
    }
    fs["camera_matrix"] >> cameraMatrix; // Read the camera matrix and distortion coefficients from the file
    fs["dist_coeffs"] >> distCoeffs; // Close the file storage after reading the parameters
    fs.release();
    std::cout << "Loaded camera matrix:\n" << cameraMatrix << std::endl;
    std::cout << "Loaded distortion coefficients:\n" << distCoeffs << std::endl;

    cv::VideoCapture cap(0);
    if (!cap.isOpened()) { // Check if the camera was opened successfully
        std::cerr << "Cannot open camera." << std::endl;
        return -1;
    }

    cv::Size boardSize(7, 7); // number of internal corners
    float squareSize = 1.0f;  // size of a square in your chosen units
    std::vector<cv::Point3f> objectPoints;
    for (int i = 0; i < boardSize.height; i++) { // Generate 3D object points for the chessboard corners
        for (int j = 0; j < boardSize.width; j++) { // The chessboard is assumed to be on the XY plane with Z=0, and the origin at the top-left corner
            objectPoints.push_back(cv::Point3f(j * squareSize, -i * squareSize, 0));
        }
    }

    cv::Mat frame;
    while (true) { // Capture video frames and process them
        cap >> frame;
        if (frame.empty()) break; // Check if the frame was captured successfully

        std::vector<cv::Point2f> imagePoints;
        bool found = cv::findChessboardCorners(frame, boardSize, imagePoints,
                                               cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE);
        if (found) { // If the chessboard corners are found, draw them and estimate the camera pose
            cv::drawChessboardCorners(frame, boardSize, imagePoints, found);

            cv::Mat rvec, tvec;
            bool solved = cv::solvePnP(objectPoints, imagePoints, 
                                       cameraMatrix, distCoeffs, rvec, tvec); // Estimate the camera pose (rotation and translation vectors) using solvePnP
            if (solved) { // If pose estimation is successful, print the rotation and translation vectors
                cv::Mat R;
                cv::Rodrigues(rvec, R);

                std::cout << "--- Pose ---" << std::endl; // Print the rotation matrix and translation vector to the console
                std::cout << "Rotation matrix:\n" << R << std::endl;
                std::cout << "Translation vector:\n" << tvec << std::endl;

                std::vector<cv::Point3f> axisPoints;
                axisPoints.push_back(cv::Point3f(0,0,0));
                axisPoints.push_back(cv::Point3f(3*squareSize,0,0)); // X axis
                axisPoints.push_back(cv::Point3f(0,3*squareSize,0)); // Y axis
                axisPoints.push_back(cv::Point3f(0,0,-3*squareSize)); // Z axis

                std::vector<cv::Point2f> imgPoints;
                cv::projectPoints(axisPoints, rvec, tvec, cameraMatrix, distCoeffs, imgPoints);

                cv::line(frame, imgPoints[0], imgPoints[1], cv::Scalar(0,0,255), 2); // X - red
                cv::line(frame, imgPoints[0], imgPoints[2], cv::Scalar(0,255,0), 2); // Y - green
                cv::line(frame, imgPoints[0], imgPoints[3], cv::Scalar(255,0,0), 2); // Z - blue
            }
        }

        cv::imshow("Camera Pose", frame);
        char key = (char)cv::waitKey(30);
        if (key == 27) break; // ESC to quit
    }

    cap.release();
    cv::destroyAllWindows();
    return 0;
}