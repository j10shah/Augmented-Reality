/*
 * Name: Jay Shah
 * Date: 03/11/2026
 * Purpose: Extension - ORB Feature Tracking for Augmented Reality.
 * Detects ORB features in a reference image and matches them
 * to features detected in the live camera feed.
 * compiles with: g++ -std=c++17 src/orb_feature_tracking.cpp -o orb_feature_tracking `pkg-config --cflags --libs opencv4`
 * Run: ./orb_feature_tracking
 */

#include <opencv2/opencv.hpp>
#include <opencv2/features2d.hpp>
#include <iostream>

using namespace cv;
using namespace std;

int main()
{
    // Load reference target image
    Mat target = imread("data/target.jpg", IMREAD_GRAYSCALE);

    if(target.empty())
    {
        cout<<"Error: target image not found"<<endl;
        return -1;
    }

    // Open camera
    VideoCapture cap(0);

    if(!cap.isOpened())
    {
        cout<<"Error: camera failed"<<endl;
        return -1;
    }

    // Create ORB detector
    Ptr<ORB> orb = ORB::create(1000);

    vector<KeyPoint> kpTarget;
    Mat descTarget;

    orb->detectAndCompute(target, noArray(), kpTarget, descTarget);

    cout<<"Target features detected: "<<kpTarget.size()<<endl;

    BFMatcher matcher(NORM_HAMMING);

    Mat frame, gray;

    while(true)
    {
        cap >> frame;

        if(frame.empty()) break;

        cvtColor(frame, gray, COLOR_BGR2GRAY);

        vector<KeyPoint> kpFrame;
        Mat descFrame;

        orb->detectAndCompute(gray, noArray(), kpFrame, descFrame);

        if(descFrame.empty()) continue;

        vector<DMatch> matches;

        matcher.match(descTarget, descFrame, matches);

        sort(matches.begin(), matches.end(),
             [](DMatch a, DMatch b){ return a.distance < b.distance; });

        int numGoodMatches = min(50, (int)matches.size());

        vector<DMatch> goodMatches(matches.begin(),
                                   matches.begin()+numGoodMatches);

        Mat matchImage;

        drawMatches(
            target, kpTarget,
            frame, kpFrame,
            goodMatches,
            matchImage,
            Scalar::all(-1),
            Scalar::all(-1),
            vector<char>(),
            DrawMatchesFlags::NOT_DRAW_SINGLE_POINTS
        );

        imshow("ORB Feature Tracking", matchImage);

        char key = waitKey(30);

        if(key == 27)
            break;
    }

    cap.release();
    destroyAllWindows();

    return 0;
}