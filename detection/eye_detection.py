"""Live circle detection on the webcam stream, used to mark the eyes.

Every frame is median filtered and searched with OpenCV's Hough circle
transform. The script detects circles with a radius of 10 to 30 pixels, so it
marks any such circle, not only eyes. Press ``q`` to quit.

Author: Wael Eskeif
"""

import cv2 as cv
import numpy as np

cap = cv.VideoCapture(0)

while cap.isOpened():
    success, frame = cap.read()
    if not success:
        break

    gray = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)

    # A strong median filter suppresses noise that would produce false circles.
    gray_blurred = cv.medianBlur(gray, 15)

    circles = cv.HoughCircles(gray_blurred, cv.HOUGH_GRADIENT, dp=1.2, minDist=20,
                              param1=50, param2=30, minRadius=10, maxRadius=30)

    if circles is not None:
        circles = np.round(circles[0, :]).astype("int")
        for (center_x, center_y, radius) in circles:
            cv.circle(frame, (center_x, center_y), radius, (0, 255, 0), 2)

    cv.imshow('Eye Detection', frame)

    if cv.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv.destroyAllWindows()
