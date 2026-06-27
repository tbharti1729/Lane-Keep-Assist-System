import cv2 as cv
import numpy as np

prev_left_fit = None
prev_right_fit = None


def canny(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 100, 200)
    return edges


def roi(img):
    mask = np.zeros_like(img)
    h, w = img.shape[:2]

    trap = np.array([[
        (int(0.02 * w), int(h)),  # left bottom (a little more to the left)
        (int(0.30 * w), int(0.63 * h)),  # left top moved down -> shorter height (0.70 vs 0.60)
        (int(0.70 * w), int(0.63 * h)),  # right top moved down and wider
        (int(0.95 * w), int(h))  # right bottom (a little more to the right)
    ]], dtype=np.int32)

    """trap = np.array([[
        (int(0.02 * w), int(h)),  # left bottom (a little more to the left)
        (int(0.30 * w), int(0.69 * h)),  # left top moved down -> shorter height (0.70 vs 0.60)
        (int(0.67 * w), int(0.65 * h)),  # right top moved down and wider
        (int(0.93 * w), int(h))  # right bottom (a little more to the right)
    ]], dtype=np.int32)"""

    cv.fillPoly(mask, trap, 255)
    masked = cv.bitwise_and(img, mask)
    return masked


def perspective(img):
    h, w = img.shape[:2]
    src = np.float32([
        [0.02 * w, h],
        [0.30 * w, 0.63 * h],
        [0.70 * w, 0.63 * h],
        [0.95 * w, h]
    ])

    # Destination: keep a central, rectangular bird-eye span.
    # Use slightly wider dst so final lanes are not pushed too close to edges
    dst = np.float32([
        [0.12 * w, h],
        [0.12 * w, 0],
        [0.86 * w, 0],
        [0.86 * w, h]
    ])
    """src = np.float32([
        [0.02 * w, h],
        [0.30 * w, 0.69 * h],
        [0.67 * w, 0.65 * h],
        [0.93 * w, h]
    ])

    dst = np.float32([
        [0.2 * w, h],
        [0.2 * w, 0],
        [0.8 * w, 0],
        [0.8 * w, h]
    ])"""

    matrix = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(img, matrix, (w, h))
    return warped


# put these near the top of the file, outside the function
#prev_left_fit = None
#prev_right_fit = None
#alpha = 0.2  # smaller = smoother, larger = more responsive


def sliding_window(binary_warped):
    #global prev_left_fit, prev_right_fit

    out_img = np.dstack((binary_warped, binary_warped, binary_warped))

    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
    midpoint = histogram.shape[0] // 2

    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint

    nwindows = 15
    margin = 90
    minpix = 25
    window_height = binary_warped.shape[0] // nwindows

    nonzero = binary_warped.nonzero()
    nonzeroy = np.array(nonzero[0])
    nonzerox = np.array(nonzero[1])

    leftx_current = leftx_base
    rightx_current = rightx_base

    left_lane_inds = []
    right_lane_inds = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height

        win_xleft_low = max(int(leftx_current - margin), 0)
        win_xleft_high = min(int(leftx_current + margin), binary_warped.shape[1])

        win_xright_low = max(int(rightx_current - margin), 0)
        win_xright_high = min(int(rightx_current + margin), binary_warped.shape[1])

        cv.rectangle(
            out_img,
            (win_xleft_low, int(win_y_low)),
            (win_xleft_high, int(win_y_high)),
            (0, 255, 0),
            2
        )

        cv.rectangle(
            out_img,
            (win_xright_low, int(win_y_low)),
            (win_xright_high, int(win_y_high)),
            (0, 255, 0),
            2
        )

        good_left_inds = (
            (nonzeroy >= win_y_low) &
            (nonzeroy < win_y_high) &
            (nonzerox >= win_xleft_low) &
            (nonzerox < win_xleft_high)
        ).nonzero()[0]

        good_right_inds = (
            (nonzeroy >= win_y_low) &
            (nonzeroy < win_y_high) &
            (nonzerox >= win_xright_low) &
            (nonzerox < win_xright_high)
        ).nonzero()[0]

        left_lane_inds.append(good_left_inds)
        right_lane_inds.append(good_right_inds)

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))

        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))

    left_fit = None
    right_fit = None
    ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])


    left_lane_inds = np.concatenate(left_lane_inds) if left_lane_inds else np.array([])
    right_lane_inds = np.concatenate(right_lane_inds) if right_lane_inds else np.array([])

    # fallback if one side is weak
    if len(left_lane_inds) > 0:
        leftx = nonzerox[left_lane_inds]
        lefty = nonzeroy[left_lane_inds]
        left_fit = np.polyfit(lefty, leftx, 2)
        #print("Left Fit:", left_fit)


        ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]

        for i in range(len(ploty) - 1):
            cv.line(
                out_img,
                (int(left_fitx[i]), int(ploty[i])),
                (int(left_fitx[i + 1]), int(ploty[i + 1])),
                (255, 0, 0),
                3
            )

    if len(right_lane_inds) > 0:
        rightx = nonzerox[right_lane_inds]
        righty = nonzeroy[right_lane_inds]
        right_fit = np.polyfit(righty, rightx, 2)
        #print("Right Fit:", right_fit)


        ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

        for i in range(len(ploty) - 1):
            cv.line(
                out_img,
                (int(right_fitx[i]), int(ploty[i])),
                (int(right_fitx[i + 1]), int(ploty[i + 1])),
                (0, 0, 255),
                3

            )
    # lane area fill
    if left_fit is not None and right_fit is not None:

        left_fitx = left_fit[0] * ploty**2 + left_fit[1] * ploty + left_fit[2]
        right_fitx = right_fit[0] * ploty**2 + right_fit[1] * ploty + right_fit[2]

        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])

        pts_right = np.array([
            np.flipud(np.transpose(np.vstack([right_fitx, ploty])))
        ])

        pts = np.hstack((pts_left, pts_right))

        overlay = out_img.copy()

        cv.fillPoly(
            overlay,
            np.int32([pts]),
            (0, 255, 0)
        )

        out_img = cv.addWeighted(
            overlay,
            0.3,
            out_img,
            0.7,
            0
        )
    return out_img, left_fit, right_fit, ploty


cap = cv.VideoCapture("vid2.mp4")

while True:
    isTrue, frame = cap.read()
    if not isTrue:
        break

    frame = cv.resize(frame, (750, 750))

    edge = canny(frame)
    masked = roi(edge)
    bird_eye = perspective(masked)
    lane_output , left_fit , right_fit , ploty = sliding_window(bird_eye)



#offset
    y_eval = np.max(ploty)
    left_x = left_fit[0] * y_eval ** 2 + left_fit[1] * y_eval + left_fit[2]
    right_x = right_fit[0] * y_eval ** 2 + right_fit[1] * y_eval + right_fit[2]
    lane_center = (left_x + right_x) / 2
    vehicle_center = frame.shape[1] / 2
    offset = vehicle_center - lane_center




#yaw
    lane_center_fit = (left_fit + right_fit) / 2

    slope = (
            2 * lane_center_fit[0] * y_eval
            + lane_center_fit[1]
    )

    yaw_angle = np.arctan(slope)
    yaw_deg = np.degrees(yaw_angle)

    print("Yaw:", yaw_deg)



#curve
    ym_per_pix = 30 / 720

    lane_width_px = right_x-left_x
    xm_per_pix = 3.7 / lane_width_px
    print("metre per pixel: ", xm_per_pix)

    # ---------------- CURVATURE (κ in m^-1) ----------------

    # convert lane polynomials to real-world coordinates

    left_fit_m = np.polyfit(
        ploty * ym_per_pix,
        (left_fit[0] * ploty ** 2 +
         left_fit[1] * ploty +
         left_fit[2]) * xm_per_pix,
        2
    )

    right_fit_m = np.polyfit(
        ploty * ym_per_pix,
        (right_fit[0] * ploty ** 2 +
         right_fit[1] * ploty +
         right_fit[2]) * xm_per_pix,
        2
    )

    y_eval_m = np.max(ploty) * ym_per_pix

    # left lane curvature κ

    left_f_prime = (
            2 * left_fit_m[0] * y_eval_m
            + left_fit_m[1]
    )

    left_f_dprime = 2 * left_fit_m[0]

    left_kappa = (
            left_f_dprime /
            ((1 + left_f_prime ** 2) ** 1.5)
    )

    # right lane curvature κ

    right_f_prime = (
            2 * right_fit_m[0] * y_eval_m
            + right_fit_m[1]
    )

    right_f_dprime = 2 * right_fit_m[0]

    right_kappa = (
            right_f_dprime /
            ((1 + right_f_prime ** 2) ** 1.5)
    )

    # average road curvature

    avg_kappa = (left_kappa + right_kappa) / 2.0


    offset_meters = offset * xm_per_pix




    cv.putText(
        lane_output,
        f"Offset: {offset_meters:.2f} m",
        (50, 50),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv.putText(
        lane_output,
        f"Yaw Angle: {yaw_deg:.2f} deg",
        (50, 75),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv.putText(
        lane_output,
        f"Left Curvature: {left_kappa:.5f} 1/m",
        (50, 100),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    cv.putText(
        lane_output,
        f"right curvature: {right_kappa:.5f} 1/m",
        (50, 125),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    cv.putText(
        lane_output,
        f"Avg: {avg_kappa:.5f} 1/m",
        (50, 150),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv.imshow("Frame", frame)
    #cv.imshow("Edges", edge)
    #cv.imshow("ROI", masked)
    #cv.imshow("Bird Eye", bird_eye)
    cv.imshow("Lane Detection", lane_output)

    print("Offset (m):", offset_meters)
    print(
        f"Left κ: {left_kappa:.5f} 1/m   "
        f"Right κ: {right_kappa:.5f} 1/m   "
        f"Avg κ: {avg_kappa:.5f} 1/m"
    )
    print("")

    if cv.waitKey(20) & 0xFF == ord('d'):
        break

cap.release()
cv.destroyAllWindows()