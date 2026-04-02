/*
 * Name: Jay Shah
 * Date: 03/11/2026
 * Purpose: Extension - Augmented Reality Scene with Multiple Objects
 * house, tree, and an animated bird moving above the chessboard.
 * Compile: g++ src/ar_scene_extension.cpp -o src/ar_scene_extension `pkg-config --cflags --libs opencv4`
 * Run: ./src/ar_scene_extension
 */

#include <opencv2/opencv.hpp>
#include <iostream>
#include <vector>
#include <cmath>

using namespace cv;
using namespace std;

int main() { 

    VideoCapture cap(0); // Open the default camera

    if(!cap.isOpened()){ // Check if we succeeded
        cout << "Error: Could not open camera" << endl;
        return -1;
    }


    Mat cameraMatrix, distCoeffs;

    FileStorage fs("data/calibration.yml", FileStorage::READ); // Open the file for reading

    if(!fs.isOpened()){ // Check if we succeeded
        cout << "Error: Could not open calibration.yml" << endl;
        return -1;
    }

    fs["camera_matrix"] >> cameraMatrix; // read camera matrix
    if (cameraMatrix.empty()) { // Check if we succeeded
        cerr << "Error: camera_matrix not found in calibration.yml" << endl;
        return -1;
    }

    vector<double> distData;
    fs["distortion_coefficients"] >> distData;         // read into the vector
    distCoeffs = Mat(distData, true).reshape(1, 1);    // then convert to Mat
    if (distCoeffs.empty()) { // Check if we succeeded
        cerr << "Error: distortion_coefficients not found in calibration.yml" << endl;
        return -1;
    }

    fs.release();

    cout << "Loaded calibration successfully." << endl;


    Size patternSize(7,7); // 7x7 chessboard pattern

    vector<Point3f> boardPoints; // 3D points in the chessboard coordinate system

    for(int i=0;i<7;i++){ // Loop through rows
        for(int j=0;j<7;j++){ // Loop through columns
            boardPoints.push_back(Point3f(j,-i,0));
        }
    }

    float angle = 0.0;

    Mat frame, gray;

    while(true){ // Main loop

        cap >> frame;

        if(frame.empty()) // Check if we succeeded
            break;

        cvtColor(frame, gray, COLOR_BGR2GRAY); // Convert to grayscale for corner detection

        vector<Point2f> corners; // 2D points in the image plane

        bool found = findChessboardCorners(gray, patternSize, corners);

        if(found){ // If corners are found, refine their positions and proceed with pose estimation

            drawChessboardCorners(frame, patternSize, corners, found);

            Mat rvec, tvec;

            solvePnP(boardPoints, corners, cameraMatrix, distCoeffs, rvec, tvec); // Estimate pose


            vector<Point3f> house = { // base

                {2,-2,1},{5,-2,1},{5,-5,1},{2,-5,1},
                {2,-2,3},{5,-2,3},{5,-5,3},{2,-5,3},
                {3.5,-3.5,5}
            };

            vector<Point2f> house2D;

            projectPoints(house, rvec, tvec, cameraMatrix, distCoeffs, house2D); // Project 3D points to 2D image plane

            Scalar houseColor(0,255,0);

            // Draw the house edges
            line(frame, house2D[0], house2D[1], houseColor,2);
            line(frame, house2D[1], house2D[2], houseColor,2);
            line(frame, house2D[2], house2D[3], houseColor,2);
            line(frame, house2D[3], house2D[0], houseColor,2);

            line(frame, house2D[4], house2D[5], houseColor,2);
            line(frame, house2D[5], house2D[6], houseColor,2);
            line(frame, house2D[6], house2D[7], houseColor,2);
            line(frame, house2D[7], house2D[4], houseColor,2);

            line(frame, house2D[0], house2D[4], houseColor,2);
            line(frame, house2D[1], house2D[5], houseColor,2);
            line(frame, house2D[2], house2D[6], houseColor,2);
            line(frame, house2D[3], house2D[7], houseColor,2);

            line(frame, house2D[4], house2D[8], houseColor,2);
            line(frame, house2D[5], house2D[8], houseColor,2);
            line(frame, house2D[6], house2D[8], houseColor,2);
            line(frame, house2D[7], house2D[8], houseColor,2);


            vector<Point3f> tree = { // trunk
                {1,-6,0},
                {1,-6,3},
                {0.5,-6,3},
                {1.5,-6,3},
                {1,-6,4}
            };

            vector<Point2f> tree2D;
             
            // Project the tree points to 2D image plane
            projectPoints(tree, rvec, tvec, cameraMatrix, distCoeffs, tree2D);

            line(frame, tree2D[0], tree2D[1], Scalar(0,150,0),3);

            line(frame, tree2D[2], tree2D[4], Scalar(0,255,0),2);
            line(frame, tree2D[3], tree2D[4], Scalar(0,255,0),2);
            line(frame, tree2D[2], tree2D[3], Scalar(0,255,0),2);

            vector<Point3f> tower = { // base tower
                {6,-6,0},
                {6,-6,4},
                {6,-6,6}
            };

            vector<Point2f> tower2D;

            // Project the tower points to 2D image plane
            projectPoints(tower, rvec, tvec, cameraMatrix, distCoeffs, tower2D);

            line(frame, tower2D[0], tower2D[1], Scalar(255,0,0),3);
            line(frame, tower2D[1], tower2D[2], Scalar(255,0,0),2);


            angle += 0.05;

            float radius = 3;

            float x = 3.5 + radius * cos(angle); // bird moves in a circular path above the chessboard
            float y = -3.5 + radius * sin(angle);

            vector<Point3f> ufo = {

                {x,y,5},
                {x+0.5f,y,5},
                {x+0.25f,y,6}

            };

            vector<Point2f> ufo2D; // Project the bird points to 2D image plane

            projectPoints(ufo, rvec, tvec, cameraMatrix, distCoeffs, ufo2D);

            line(frame, ufo2D[0], ufo2D[1], Scalar(255,0,255),2);
            line(frame, ufo2D[1], ufo2D[2], Scalar(255,0,255),2);
            line(frame, ufo2D[2], ufo2D[0], Scalar(255,0,255),2);
        }

        imshow("AR Scene Extension", frame); // Display the augmented reality scene

        char key = waitKey(30);

        if(key == 27)
            break;
    }

    cap.release();
    destroyAllWindows();

    return 0;
}