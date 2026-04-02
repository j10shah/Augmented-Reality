/*
 * Name: Jay Shah
 * Date: 03/11/2026
 * Purpose: Extension - Augmented Reality using a non-checkerboard target.
 *          User selects 4 points on an image and a 3D cube is rendered.
 * Compile: g++ src/ar_image_target.cpp -o src/ar_image_target `pkg-config --cflags --libs opencv4`
 * Run: ./src/ar_image_target
 */

#include <opencv2/opencv.hpp>
#include <iostream>

using namespace cv;
using namespace std;

vector<Point2f> clickedPoints; // This will hold the 2D coordinates of the points clicked by the user on the image, which will be used as the corners of the target for pose estimation.

void mouseCallback(int event, int x, int y, int flags, void* userdata) // This is the mouse callback function that will be called whenever the user clicks on the image. It checks if the left mouse button was clicked and if we have less than 4 points, it adds the clicked point to the clickedPoints vector and prints the coordinates of the selected point.
{
    if(event == EVENT_LBUTTONDOWN && clickedPoints.size() < 4) // Check if the left mouse button was clicked and if we have less than 4 points
    {
        clickedPoints.push_back(Point2f(x,y)); // Add the clicked point to the clickedPoints vector
        cout << "Point selected: " << x << " " << y << endl;
    }
}

int main() // The main function initializes the video capture, loads the camera calibration parameters, sets up the mouse callback for user interaction, and enters a loop to capture frames from the camera, detect the selected points, estimate the pose of the target, and render a 3D cube on top of the target in real-time. The loop continues until the user presses the ESC key to exit.
{
    VideoCapture cap(0);

    if(!cap.isOpened()) // Check if the camera opened successfully
    {
        cout<<"Camera failed"<<endl;
        return -1;
    }

    // Load calibration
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

    Mat frame;

    namedWindow("AR Image Target"); // Create a window to display the video feed and augmented reality content
    setMouseCallback("AR Image Target", mouseCallback);

    vector<Point3f> objectPoints = // These are the 3D coordinates of the corners of the target in the target's local coordinate system. The user will click on the corresponding 2D points in the image, and these 3D points will be used for pose estimation.
    {
        {0,0,0},
        {5,0,0},
        {5,-5,0},
        {0,-5,0}
    };

    while(true) // Main loop to capture frames from the camera, detect the selected points, estimate the pose of the target, and render a 3D cube on top of the target in real-time. The loop continues until the user presses the ESC key to exit.
    {
        cap >> frame;

        if(frame.empty()) break;

        for(int i=0;i<clickedPoints.size();i++) // Draw circles on the selected points for better visualization. The user will click on the corners of the target in the image, and these circles will help indicate which points have been selected.
        {
            circle(frame, clickedPoints[i],5,Scalar(0,255,0), -1);
        }

        if(clickedPoints.size()==4) // If we have 4 points, we can proceed with pose estimation and rendering the cube. The 4 points correspond to the corners of the target, and we will use these points along with the known 3D coordinates of the target corners to estimate the camera pose and render a cube on top of the target.
        {
            for(int i=0;i<4;i++) // Draw lines between the selected points to visualize the target. This will help the user see the outline of the target they have selected, which will be used for pose estimation.
                line(frame,clickedPoints[i],clickedPoints[(i+1)%4],Scalar(0,255,0),2); // Draw lines between the selected points to visualize the target. The lines connect the points in a loop, creating a quadrilateral that represents the target.

            Mat rvec,tvec;

            solvePnP(objectPoints,clickedPoints,cameraMatrix,distCoeffs,rvec,tvec);

            vector<Point3f> cube = // These are the 3D coordinates of the corners of a cube that we want to render on top of the target. The first 4 points are the bottom face of the cube, the next 4 points are the top face, and the last 4 points are the edges connecting the bottom and top faces. The cube will be rendered using these points after projecting them onto the image plane using the estimated camera pose.
            {
                {1,-1,0},{4,-1,0},{4,-4,0},{1,-4,0},
                {1,-1,3},{4,-1,3},{4,-4,3},{1,-4,3}
            };

            vector<Point2f> projected;

            projectPoints(cube,rvec,tvec,cameraMatrix,distCoeffs,projected);

            for(int i=0;i<4;i++) // Draw lines between the projected points to visualize the cube on top of the target. The first 4 points are the bottom face of the cube, the next 4 points are the top face, and the last 4 points are the edges connecting the bottom and top faces. The lines will help visualize the cube in 3D space on top of the target.
            {
                line(frame,projected[i],projected[(i+1)%4],Scalar(255,0,0),2);
                line(frame,projected[i+4],projected[((i+1)%4)+4],Scalar(255,0,0),2);
                line(frame,projected[i],projected[i+4],Scalar(255,0,0),2);
            }
        }

        imshow("AR Image Target",frame);

        char key=waitKey(30);

        if(key==27) break; // If the user presses the ESC key (key code 27), break the loop and end the program

        if(key=='r') clickedPoints.clear();
    }

    cap.release();
    destroyAllWindows();
}