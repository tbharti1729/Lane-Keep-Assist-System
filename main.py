import cv2 as cv
import numpy as np


def canny(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    canny = cv.Canny(blur, 125, 175)
    return canny

def roi(img):

    mask = np.zeros_like(img)

    h, w = img.shape

    trap = np.array([[
        (int(0.1 * w), h),
        (int(0.4 * w), int(0.6 * h)),
        (int(0.6 * w), int(0.6 * h)),
        (int(0.9 * w), h)
    ]])

    cv.fillPoly(mask, trap, 255)
    masked = cv.bitwise_and(img, mask)
    return masked


def display_lines(img, lines):

    line_img = np.zeros_like(img)

    if lines is not None:

        for line in lines:

            x1, y1, x2, y2 = line.reshape(4)

            cv.line(line_img,
                    (x1, y1),
                    (x2, y2),
                    (0,255,0),
                    5)

    return line_img

def perspective(img):
    h,w =img.shape[:2]
    src = np.float32([
        [0.1 * w, h],
        [0.4 * w, 0.6 * h],
        [0.6 * w, 0.6 * h],
        [0.9 * w, h]
    ])

    """dst = np.float32([
        [200, h],
        [200 ,0],
        [500 ,0],
        [500,h]
    ])"""

    dst = np.float32([
        [0.1 * w, h],
        [0.1 * w, 0],
        [0.9 * w, 0],
        [0.9 * w, h]
    ])

    matrix = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(img, matrix, (w,h))
    return warped

capture = cv.VideoCapture("vid2.mp4")

while True:

    isTrue , frame= capture.read()
    if not isTrue:
        break

    #cv.imshow("video" ,frame)
    frame = cv.resize(frame, (750, 750))  #roi
    edge = canny(frame)
    masked1 = roi(edge)

    bird_eye = perspective(masked1) #bev


    lines = cv.HoughLinesP(           #htl
        masked1,
        2,
        np.pi / 180,
        100,
        minLineLength=40,
        maxLineGap=5
    )
    line_img = display_lines(frame, lines)
    combo = cv.addWeighted(frame, 0.8,
                           line_img, 1,
                           1)





    cv.imshow("ROI", masked1)

    cv.imshow("Lines", combo)

    cv.imshow("Bird Eye", bird_eye)

    if cv.waitKey(20) & 0xFF==ord('d'):
        break

capture.release()
cv.destroyAllWindows()