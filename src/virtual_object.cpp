/*
 * Name: Jay Shah
 * Date: 03/10/2026
 * Purpose: Task 6 - Create and project a virtual 3D object above
 *          the chessboard using camera pose estimation.
 * Compile: g++ src/virtual_object.cpp -o src/virtual_object `pkg-config --cflags --libs opencv4`
 * Run: ./src/virtual_object
 */

#include <opencv2/opencv.hpp>
#include <opencv2/calib3d.hpp>
#include <iostream>
#include <vector>

int main() { 

    cv::Mat cameraMatrix, distCoeffs;

    cv::FileStorage fs("data/calibration.yml", cv::FileStorage::READ); // Open the calibration file for reading
    if(!fs.isOpened()){ // Check if the file was opened successfully, if not print an error message and exit
        std::cerr<<"Failed to open calibration file"<<std::endl;
        return -1;
    }

    fs["camera_matrix"] >> cameraMatrix; // Read the camera matrix from the file and store it in the cameraMatrix variable
    fs["dist_coeffs"] >> distCoeffs; // Read the distortion coefficients from the file and store them in the distCoeffs variable
    fs.release();

    cv::VideoCapture cap(0);
    if(!cap.isOpened()){ // Check if the camera was opened successfully, if not print an error message and exit
        std::cerr<<"Cannot open camera"<<std::endl;
        return -1;
    }

    cv::Size boardSize(7,7); // Define the size of the chessboard pattern (number of inner corners per row and column)
    float squareSize = 1.0f;

    std::vector<cv::Point3f> boardPoints;

    for(int i=0;i<boardSize.height;i++){ // Iterate through each row of the chessboard pattern
        for(int j=0;j<boardSize.width;j++){ // For each corner in the chessboard pattern, calculate its 3D coordinates based on its position and the size of the squares, and add it to the boardPoints vector
            boardPoints.push_back(
                cv::Point3f(j*squareSize,-i*squareSize,0)
            );
        }
    }


    std::vector<cv::Point3f> object3D = { // Define the 3D coordinates of the corners of the virtual object (a cube in this case)

        {2,-2,1},
        {5,-2,1},
        {5,-5,1},
        {2,-5,1},

        {2,-2,3},
        {5,-2,3},
        {5,-5,3},
        {2,-5,3},

        {3.5,-3.5,5},

        {4.5,-2.5,3},
        {4.5,-2.5,4.5},

        {3.5,-3.5,5},
        {3.5,-3.5,7}
    };

    cv::Mat frame;

    while(true){ // Capture each frame from the camera

        cap >> frame;
        if(frame.empty()) break; // If the frame is empty, break the loop

        std::vector<cv::Point2f> corners;

        bool found = cv::findChessboardCorners( // Try to find the chessboard corners in the current frame, if found, refine their positions and draw them on the frame
            frame,
            boardSize,
            corners,
            cv::CALIB_CB_ADAPTIVE_THRESH + cv::CALIB_CB_NORMALIZE_IMAGE
        );

        if(found){ // If the chessboard corners were found, convert the frame to grayscale, refine the corner positions using cornerSubPix, and draw the corners on the frame. Then, use solvePnP to estimate the camera pose (rotation and translation vectors) based on the 3D coordinates of the chessboard corners and their corresponding 2D coordinates in the image. If the pose estimation is successful, project the 3D points of the virtual object onto the image plane using projectPoints and draw lines between the projected points to visualize the virtual object on top of the chessboard.

            cv::Mat gray;
            cv::cvtColor(frame, gray, cv::COLOR_BGR2GRAY);

            cv::cornerSubPix( // Refine the corner positions for better accuracy
                gray,
                corners,
                cv::Size(11,11),
                cv::Size(-1,-1),
                cv::TermCriteria( // Set the termination criteria for corner refinement, using both a maximum number of iterations and a desired accuracy
                    cv::TermCriteria::EPS + cv::TermCriteria::COUNT,
                    30,
                    0.1
                )
            );

            cv::drawChessboardCorners(frame,boardSize,corners,found); // Draw the detected corners on the original frame

            cv::Mat rvec,tvec;

            bool solved = cv::solvePnP( // Estimate the camera pose using solvePnP, which takes the 3D coordinates of the chess
                boardPoints,
                corners,
                cameraMatrix,
                distCoeffs,
                rvec,
                tvec,
                false,
                cv::SOLVEPNP_ITERATIVE
            );

            if(solved){ // If the pose estimation was successful, project the 3D points of the virtual object onto the image plane and draw lines between the projected points to visualize the virtual object on top of the chessboard

                std::vector<cv::Point2f> projected; // This will hold the 2D coordinates of the projected points of the virtual object

                cv::projectPoints( // Project the 3D points of the virtual object onto the image plane using the estimated camera pose (rotation and translation vectors), camera matrix, and distortion coefficients
                    object3D,
                    rvec,
                    tvec,
                    cameraMatrix,
                    distCoeffs,
                    projected
                );

                // Draw lines between the projected points to visualize the virtual object (a cube in this case) on top of the chessboard. The first 4 points are the bottom face of the cube, the next 4 points are the top face, and the last 4 points are the edges connecting the bottom and top faces.
                cv::line(frame,projected[0],projected[1],{0,255,0},3);
                cv::line(frame,projected[1],projected[2],{0,255,0},3);
                cv::line(frame,projected[2],projected[3],{0,255,0},3);
                cv::line(frame,projected[3],projected[0],{0,255,0},3);

                cv::line(frame,projected[4],projected[5],{255,0,0},3);
                cv::line(frame,projected[5],projected[6],{255,0,0},3);
                cv::line(frame,projected[6],projected[7],{255,0,0},3);
                cv::line(frame,projected[7],projected[4],{255,0,0},3);

                for(int i=0;i<4;i++){ // Draw lines connecting the bottom face of the cube to the top face, using a different color for better visualization
                    cv::line(frame,projected[i],projected[i+4],{0,0,255},3);
                }

                for(int i=4;i<8;i++){ // Draw lines connecting the top face of the cube to the apex point (the last point in the object3D vector), using different colors for better visualization
                    cv::line(frame,projected[i],projected[8],{255,255,0},3);
                }

                cv::line(frame,projected[9],projected[10],{0,255,255},4); // Draw an additional edge from the top face to a point above it to create a roof-like structure, using a different color for better visualization

                cv::line(frame,projected[11],projected[12],{255,0,255},4);
            }
        }

        cv::imshow("Augmented Reality Object",frame);

        char key = cv::waitKey(30); // Wait for a key press for 30 milliseconds, and if the user presses the ESC key (key code 27), break the loop and end the program
        if(key==27) break;
    }

    cap.release();
    cv::destroyAllWindows();

    return 0;
}