import cv2 as cv
import numpy as np

class LaneKalmanFilter:
    def __init__(self, process_noise=0.01, measurement_noise=0.5):
        self.kf = cv.KalmanFilter(2, 1)

        self.kf.transitionMatrix = np.array(
            [[1, 1],
             [0, 1]], dtype=np.float32
        )

        self.kf.measurementMatrix = np.array(
            [[1, 0]], dtype=np.float32
        )

        self.kf.processNoiseCov = (
            np.eye(2, dtype=np.float32) * process_noise
        )

        self.kf.measurementNoiseCov = np.array(
            [[measurement_noise]], dtype=np.float32
        )

        self.kf.errorCovPost = (
            np.eye(2, dtype=np.float32)
        )

        self.initialized = False

    def update(self, measurement):

        if not self.initialized:
            self.kf.statePost = np.array(
                [[measurement],
                 [0]],
                dtype=np.float32
            )

            self.initialized = True
            return measurement

        self.kf.predict()

        self.kf.correct(
            np.array(
                [[np.float32(measurement)]]
            )
        )

        return float(self.kf.statePost[0][0])

prev_left_fit = None
prev_right_fit = None


def canny(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 100, 200)
    return edges


def perspective(img):
    h, w = img.shape[:2]
    src = np.float32([
        [0.35 * w, h],  # left bottom (a little more to the left)
        [0.45 * w, 0.65 * h], # left top moved down -> shorter height (0.70 vs 0.60)
        [0.6 * w, 0.65 * h],  # right top moved down and wider
        [0.7 * w, h]  # right bottom (a little more to the right)
    ])

    dst = np.float32([
        [0.30 * w, h],
        [0.30 * w, 0],
        [0.70 * w, 0],
        [0.70 * w, h]
    ])

    matrix = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(img, matrix, (w, h))
    return warped

def roi(img):
    mask = np.zeros_like(img)
    h, w = img.shape[:2]

    trap = np.array([
        [0, h],
        [0, 0],
        [w, 0],
        [w, h]
    ], dtype=np.int32)

    cv.fillPoly(mask, [np.int32(trap)], 255)
    masked = cv.bitwise_and(img, mask)
    return masked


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

kf_offset = LaneKalmanFilter(
    process_noise=0.0005,
    measurement_noise=0.005
)

kf_yaw = LaneKalmanFilter(
    process_noise=0.1,
    measurement_noise=0.5
)

kf_kappa = LaneKalmanFilter(
    process_noise=1e-6,
    measurement_noise=1e-5
)

cap = cv.VideoCapture("vid2.mp4")

while True:
    isTrue, frame = cap.read()
    if not isTrue:
        break

    frame = cv.resize(frame, (750, 750))

    edge = canny(frame)
    #masked = roi(edge)
    bird_eye = perspective(edge)
    masked = roi(bird_eye)
    lane_output , left_fit , right_fit , ploty = sliding_window(bird_eye)

    if left_fit is not None and right_fit is not None:
        h_bev = bird_eye.shape[0]

        bottom_y = h_bev - 1
        top_y = int(0.1 * h_bev)

        left_bottom = (
                left_fit[0] * bottom_y ** 2 +
                left_fit[1] * bottom_y +
                left_fit[2]
        )

        right_bottom = (
                right_fit[0] * bottom_y ** 2 +
                right_fit[1] * bottom_y +
                right_fit[2]
        )

        left_top = (
                left_fit[0] * top_y ** 2 +
                left_fit[1] * top_y +
                left_fit[2]
        )

        right_top = (
                right_fit[0] * top_y ** 2 +
                right_fit[1] * top_y +
                right_fit[2]
        )

        bottom_width = right_bottom - left_bottom
        top_width = right_top - left_top

        print(
            f"BEV Width Bottom: {bottom_width:.1f}px | "
            f"Top: {top_width:.1f}px"
        )
    if left_fit is None or right_fit is None:
        cv.imshow("Lane Detection", lane_output)
        if cv.waitKey(20) & 0xFF == ord('d'):
            break
        continue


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

    smooth_yaw = kf_yaw.update(
        yaw_deg
    )
    print(f"Yaw Angle: {smooth_yaw:.3f} deg")



#curve
    ym_per_pix = 30 / 720

    lane_width_px = right_x-left_x
    xm_per_pix = 3.7 / 650
    if lane_width_px < 200 or lane_width_px > 700:
        continue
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
    avg_kappa = (
                        left_kappa +
                        right_kappa
                ) / 2.0

    smooth_kappa = kf_kappa.update(
        avg_kappa
    )

    offset_meters = offset * xm_per_pix
    smooth_offset = kf_offset.update(
        offset_meters
    )
    cv.putText(
        lane_output,
        f"Offset: {smooth_offset:.2f} m",
        (50, 50),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv.putText(
        lane_output,
        f"Yaw Angle: {smooth_yaw:.2f} deg",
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
        f"Avg: {smooth_kappa:.5f} 1/m",
        (50, 150),
        cv.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )
    cv.line(
        lane_output,
        (int(vehicle_center), 0),
        (int(vehicle_center), lane_output.shape[0]),
        (255, 255, 0),
        2
    )

    cv.line(
        lane_output,
        (int(lane_center), 0),
        (int(lane_center), lane_output.shape[0]),
        (0, 255, 255),
        2
    )

    cv.imshow("Frame", frame)
    cv.imshow("Edges", edge)
    cv.imshow("ROI", masked)
    cv.imshow("Bird Eye", bird_eye)
    cv.imshow("Lane Detection", lane_output)

    print(f"Offset: {smooth_offset:.3f} m")
    print(
        f"Left κ: {left_kappa:.5f} 1/m   "
        f"Right κ: {right_kappa:.5f} 1/m   "
        f"Avg κ: {smooth_kappa:.5f} 1/m"
    )
    print("")



    if cv.waitKey(20) & 0xFF == ord('d'):
        break

cap.release()
cv.destroyAllWindows()