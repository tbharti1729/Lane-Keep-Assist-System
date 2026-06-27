import cv2 as cv
import numpy as np
import time


class LaneKalmanFilter:
    def __init__(self, process_noise=0.01, measurement_noise=0.5):
        self.kf = cv.KalmanFilter(2, 1)
        self.kf.transitionMatrix = np.array(
            [[1, 1],
             [0, 1]], dtype=np.float32
        )
        self.kf.measurementMatrix = np.array([[1, 0]], dtype=np.float32)
        self.kf.processNoiseCov = np.eye(2, dtype=np.float32) * process_noise
        self.kf.measurementNoiseCov = np.array([[measurement_noise]], dtype=np.float32)
        self.kf.errorCovPost = np.eye(2, dtype=np.float32)
        self.initialized = False

    def update(self, measurement):
        if not self.initialized:
            self.kf.statePost = np.array([[measurement], [0]], dtype=np.float32)
            self.initialized = True
            return measurement

        self.kf.predict()
        self.kf.correct(np.array([[np.float32(measurement)]]))
        return float(self.kf.statePost[0][0])


class PIDController:
    def __init__(
        self,
        kp,
        ki,
        kd,
        output_limit=1.0,
        integral_limit=1.0,
        rate_limit=None,
    ):
        self.kp = kp
        self.ki = ki
        self.kd = kd
        self.output_limit = abs(output_limit)
        self.integral_limit = abs(integral_limit)
        self.rate_limit = rate_limit
        self.integral = 0.0
        self.previous_error = None
        self.previous_output = 0.0

    def reset(self):
        self.integral = 0.0
        self.previous_error = None
        self.previous_output = 0.0

    def update(self, error, dt):
        dt = max(dt, 1e-3)

        self.integral += error * dt
        self.integral = float(np.clip(
            self.integral,
            -self.integral_limit,
            self.integral_limit,
        ))

        if self.previous_error is None:
            derivative = 0.0
        else:
            derivative = (error - self.previous_error) / dt

        output = (
            self.kp * error
            + self.ki * self.integral
            + self.kd * derivative
        )
        output = float(np.clip(output, -self.output_limit, self.output_limit))

        if self.rate_limit is not None:
            max_delta = self.rate_limit * dt
            output = float(np.clip(
                output,
                self.previous_output - max_delta,
                self.previous_output + max_delta,
            ))

        self.previous_error = error
        self.previous_output = output
        return output


prev_left_fit = None
prev_right_fit = None
prev_lane_width_fit = None
prev_bottom_width = None
prev_top_width = None
lane_lost_frames = 0

# Smaller = smoother and less flicker. Larger = faster response on sharp turns.
FIT_SMOOTHING_ALPHA = 0.35

# Used when only one lane is visible for a short time.
DEFAULT_LANE_WIDTH_PX = 650
LANE_WIDTH_SMOOTHING_ALPHA = 0.25

# Use a tighter search around the previous polynomial after the first lock.
# This prevents a dashed stripe from pulling the window center sideways.
TRACKING_MARGIN = 55
HISTOGRAM_MARGIN = 90

# Tune these from your BEV logs. Your good bottom widths are roughly 580-635 px.
MIN_LANE_WIDTH_PX = 520
MAX_LANE_WIDTH_PX = 700
MAX_WIDTH_JUMP_PX = 55

# Polynomial interpolation settings for dashed or striped lanes.
MIN_REAL_WINDOWS_FOR_FIT = 3
MIN_REAL_WINDOWS_WITH_PREVIOUS = 2
PREDICTED_POINT_WEIGHT = 3.0
MAX_FIT_SHIFT_PX = 85
MAX_MEAN_FIT_SHIFT_PX = 45

# Hold the previous lane only briefly. After this, reacquire from the histogram.
MAX_HOLD_FRAMES = 6

# Steering PID. Output is normalized from -1.0 to +1.0, then scaled to degrees.
# Convention: negative steering command = left, positive = right.
STEERING_LIMIT_DEG = 25.0
STEERING_RATE_LIMIT_PER_SEC = 4.0
OFFSET_ERROR_WEIGHT = 1.0
YAW_ERROR_WEIGHT = 0.8
STEER_KP = 1.15
STEER_KI = 0.02
STEER_KD = 0.10


def canny(img):
    gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    blur = cv.GaussianBlur(gray, (5, 5), 0)
    edges = cv.Canny(blur, 100, 200)
    return edges


def perspective(img):
    h, w = img.shape[:2]
    src = np.float32([
        [0.35 * w, h],
        [0.45 * w, 0.65 * h],
        [0.60 * w, 0.65 * h],
        [0.70 * w, h],
    ])

    dst = np.float32([
        [0.30 * w, h],
        [0.30 * w, 0],
        [0.70 * w, 0],
        [0.70 * w, h],
    ])

    matrix = cv.getPerspectiveTransform(src, dst)
    warped = cv.warpPerspective(img, matrix, (w, h))
    return warped


def roi(img):
    mask = np.zeros_like(img)
    h, w = img.shape[:2]
    trap = np.array([[0, h], [0, 0], [w, 0], [w, h]], dtype=np.int32)
    cv.fillPoly(mask, [trap], 255)
    return cv.bitwise_and(img, mask)


def eval_fit(fit, y):
    return fit[0] * y**2 + fit[1] * y + fit[2]


def interpolate_missing_windows(real_points, previous_fit, window_centers):
    """
    Add low-weight predicted points where dashed paint creates empty windows.
    Real detections still dominate the fit, but the previous polynomial bridges gaps.
    """
    if previous_fit is None:
        return list(real_points)

    real_by_y = {int(round(point[0])) for point in real_points}
    filled_points = list(real_points)

    for y_center in window_centers:
        y_key = int(round(y_center))
        if y_key not in real_by_y:
            predicted_x = eval_fit(previous_fit, y_center)
            filled_points.append((y_center, predicted_x, PREDICTED_POINT_WEIGHT))

    return filled_points


def fit_lane_from_window_points(real_points, previous_fit, image_shape, window_centers):
    """
    Fit x = Ay^2 + By + C from sliding-window centers.
    Missing dashed-lane sections are interpolated using low-weight predictions.
    """
    if previous_fit is None and len(real_points) < MIN_REAL_WINDOWS_FOR_FIT:
        return None

    if previous_fit is not None and len(real_points) < MIN_REAL_WINDOWS_WITH_PREVIOUS:
        return previous_fit

    points = interpolate_missing_windows(real_points, previous_fit, window_centers)
    if len(points) < MIN_REAL_WINDOWS_FOR_FIT:
        return previous_fit

    h, w = image_shape[:2]
    points = np.array(points, dtype=np.float32)
    y_points = points[:, 0]
    x_points = points[:, 1]
    weights = np.clip(points[:, 2], 1.0, 80.0)

    fit = np.polyfit(y_points, x_points, 2, w=np.sqrt(weights))

    ploty = np.linspace(0, h - 1, h)
    fitx = eval_fit(fit, ploty)

    # Reject wild fits caused by shadows/noise or one bad dashed segment.
    if np.any(fitx < -0.25 * w) or np.any(fitx > 1.25 * w):
        return previous_fit

    if previous_fit is not None:
        prev_fitx = eval_fit(previous_fit, ploty)
        max_shift = np.max(np.abs(fitx - prev_fitx))
        mean_shift = np.mean(np.abs(fitx - prev_fitx))

        if max_shift > MAX_FIT_SHIFT_PX or mean_shift > MAX_MEAN_FIT_SHIFT_PX:
            return previous_fit

        fit = FIT_SMOOTHING_ALPHA * fit + (1.0 - FIT_SMOOTHING_ALPHA) * previous_fit

    return fit


def estimate_lane_width_fit(left_fit, right_fit):
    global prev_lane_width_fit

    if left_fit is not None and right_fit is not None:
        width_fit = right_fit - left_fit
        if prev_lane_width_fit is None:
            prev_lane_width_fit = width_fit
        else:
            prev_lane_width_fit = (
                LANE_WIDTH_SMOOTHING_ALPHA * width_fit
                + (1.0 - LANE_WIDTH_SMOOTHING_ALPHA) * prev_lane_width_fit
            )
        return prev_lane_width_fit

    if prev_lane_width_fit is not None:
        return prev_lane_width_fit

    return np.array([0.0, 0.0, DEFAULT_LANE_WIDTH_PX], dtype=np.float32)


def current_lane_width_fit():
    if prev_lane_width_fit is not None:
        return prev_lane_width_fit

    return np.array([0.0, 0.0, DEFAULT_LANE_WIDTH_PX], dtype=np.float32)


def lane_pair_is_valid(left_fit, right_fit, image_shape, allow_width_jump=False):
    global prev_bottom_width, prev_top_width

    if left_fit is None or right_fit is None:
        return False

    h = image_shape[0]
    bottom_y = h - 1
    top_y = int(0.1 * h)

    bottom_width = eval_fit(right_fit, bottom_y) - eval_fit(left_fit, bottom_y)
    top_width = eval_fit(right_fit, top_y) - eval_fit(left_fit, top_y)

    if not (MIN_LANE_WIDTH_PX <= bottom_width <= MAX_LANE_WIDTH_PX):
        return False

    # Top can be smaller in imperfect BEV, but it should not collapse or invert.
    if top_width < 0.65 * MIN_LANE_WIDTH_PX or top_width > 1.15 * MAX_LANE_WIDTH_PX:
        return False

    if prev_bottom_width is not None and not allow_width_jump:
        if abs(bottom_width - prev_bottom_width) > MAX_WIDTH_JUMP_PX:
            return False

    if prev_top_width is not None and not allow_width_jump:
        if abs(top_width - prev_top_width) > 1.5 * MAX_WIDTH_JUMP_PX:
            return False

    prev_bottom_width = bottom_width
    prev_top_width = top_width
    return True


def draw_polyline(img, fit, ploty, color, thickness=3):
    if fit is None:
        return

    fitx = eval_fit(fit, ploty)
    h, w = img.shape[:2]

    for i in range(len(ploty) - 1):
        x1 = int(np.clip(fitx[i], 0, w - 1))
        x2 = int(np.clip(fitx[i + 1], 0, w - 1))
        cv.line(
            img,
            (x1, int(ploty[i])),
            (x2, int(ploty[i + 1])),
            color,
            thickness,
        )


def steering_error_from_lane(offset_meters, yaw_deg):
    yaw_rad = np.radians(yaw_deg)

    # offset_meters is positive when the vehicle is right of lane center.
    # For a normal steering convention, that should command left, so invert it.
    return -(
        OFFSET_ERROR_WEIGHT * offset_meters
        + YAW_ERROR_WEIGHT * yaw_rad
    )


def sliding_window(binary_warped):
    global lane_lost_frames, prev_bottom_width, prev_left_fit, prev_right_fit, prev_top_width

    out_img = np.dstack((binary_warped, binary_warped, binary_warped))
    histogram = np.sum(binary_warped[binary_warped.shape[0] // 2:, :], axis=0)
    midpoint = histogram.shape[0] // 2

    leftx_base = np.argmax(histogram[:midpoint])
    rightx_base = np.argmax(histogram[midpoint:]) + midpoint
    use_previous_tracking = (
        prev_left_fit is not None
        and prev_right_fit is not None
        and lane_lost_frames < MAX_HOLD_FRAMES
    )

    nwindows = 15
    minpix = 25
    window_height = binary_warped.shape[0] // nwindows

    nonzeroy, nonzerox = binary_warped.nonzero()

    left_window_points = []
    right_window_points = []
    window_centers = []

    for window in range(nwindows):
        win_y_low = binary_warped.shape[0] - (window + 1) * window_height
        win_y_high = binary_warped.shape[0] - window * window_height
        win_y_center = (win_y_low + win_y_high) / 2.0
        window_centers.append(win_y_center)

        if use_previous_tracking:
            leftx_current = int(eval_fit(prev_left_fit, win_y_center))
            left_margin = TRACKING_MARGIN
        else:
            leftx_current = leftx_base
            left_margin = HISTOGRAM_MARGIN

        if use_previous_tracking:
            rightx_current = int(eval_fit(prev_right_fit, win_y_center))
            right_margin = TRACKING_MARGIN
        else:
            rightx_current = rightx_base
            right_margin = HISTOGRAM_MARGIN

        win_xleft_low = max(int(leftx_current - left_margin), 0)
        win_xleft_high = min(int(leftx_current + left_margin), binary_warped.shape[1])
        win_xright_low = max(int(rightx_current - right_margin), 0)
        win_xright_high = min(int(rightx_current + right_margin), binary_warped.shape[1])

        cv.rectangle(
            out_img,
            (win_xleft_low, int(win_y_low)),
            (win_xleft_high, int(win_y_high)),
            (0, 255, 0),
            2,
        )
        cv.rectangle(
            out_img,
            (win_xright_low, int(win_y_low)),
            (win_xright_high, int(win_y_high)),
            (0, 255, 0),
            2,
        )

        good_left_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xleft_low)
            & (nonzerox < win_xleft_high)
        ).nonzero()[0]

        good_right_inds = (
            (nonzeroy >= win_y_low)
            & (nonzeroy < win_y_high)
            & (nonzerox >= win_xright_low)
            & (nonzerox < win_xright_high)
        ).nonzero()[0]

        if len(good_left_inds) > minpix:
            leftx_current = int(np.mean(nonzerox[good_left_inds]))
            left_window_points.append((win_y_center, leftx_current, len(good_left_inds)))

        if len(good_right_inds) > minpix:
            rightx_current = int(np.mean(nonzerox[good_right_inds]))
            right_window_points.append((win_y_center, rightx_current, len(good_right_inds)))

    left_fit = fit_lane_from_window_points(
        left_window_points,
        prev_left_fit if use_previous_tracking else None,
        binary_warped.shape,
        window_centers,
    )
    right_fit = fit_lane_from_window_points(
        right_window_points,
        prev_right_fit if use_previous_tracking else None,
        binary_warped.shape,
        window_centers,
    )

    lane_width_fit = current_lane_width_fit()

    # Short fallback: if one lane drops out, estimate it from the other lane.
    if left_fit is None and right_fit is not None:
        left_fit = right_fit - lane_width_fit

    if right_fit is None and left_fit is not None:
        right_fit = left_fit + lane_width_fit

    allow_width_jump = not use_previous_tracking

    if lane_pair_is_valid(left_fit, right_fit, binary_warped.shape, allow_width_jump):
        prev_left_fit = left_fit
        prev_right_fit = right_fit
        lane_lost_frames = 0
        estimate_lane_width_fit(left_fit, right_fit)
    elif use_previous_tracking:
        lane_lost_frames += 1
        left_fit = prev_left_fit
        right_fit = prev_right_fit
    else:
        lane_lost_frames += 1
        prev_left_fit = None
        prev_right_fit = None
        prev_bottom_width = None
        prev_top_width = None
        left_fit = None
        right_fit = None

    ploty = np.linspace(0, binary_warped.shape[0] - 1, binary_warped.shape[0])
    draw_polyline(out_img, left_fit, ploty, (255, 0, 0))
    draw_polyline(out_img, right_fit, ploty, (0, 0, 255))

    if left_fit is not None and right_fit is not None:
        left_fitx = eval_fit(left_fit, ploty)
        right_fitx = eval_fit(right_fit, ploty)

        pts_left = np.array([np.transpose(np.vstack([left_fitx, ploty]))])
        pts_right = np.array([np.flipud(np.transpose(np.vstack([right_fitx, ploty])))])
        pts = np.hstack((pts_left, pts_right))

        overlay = out_img.copy()
        cv.fillPoly(overlay, np.int32([pts]), (0, 255, 0))
        out_img = cv.addWeighted(overlay, 0.3, out_img, 0.7, 0)

    return out_img, left_fit, right_fit, ploty


kf_offset = LaneKalmanFilter(process_noise=0.0005, measurement_noise=0.005)
kf_yaw = LaneKalmanFilter(process_noise=0.1, measurement_noise=0.5)
kf_kappa = LaneKalmanFilter(process_noise=1e-6, measurement_noise=1e-5)
steering_pid = PIDController(
    kp=STEER_KP,
    ki=STEER_KI,
    kd=STEER_KD,
    output_limit=1.0,
    integral_limit=1.0,
    rate_limit=STEERING_RATE_LIMIT_PER_SEC,
)

cap = cv.VideoCapture("vid2.mp4")
last_control_time = time.perf_counter()

while True:
    isTrue, frame = cap.read()
    if not isTrue:
        break

    frame = cv.resize(frame, (750, 750))

    edge = canny(frame)
    bird_eye = perspective(edge)
    masked = roi(bird_eye)
    lane_output, left_fit, right_fit, ploty = sliding_window(masked)

    if left_fit is None or right_fit is None:
        steering_pid.reset()
        cv.imshow("Lane Detection", lane_output)
        if cv.waitKey(20) & 0xFF == ord("d"):
            break
        continue

    h_bev = bird_eye.shape[0]
    bottom_y = h_bev - 1
    top_y = int(0.1 * h_bev)

    left_bottom = eval_fit(left_fit, bottom_y)
    right_bottom = eval_fit(right_fit, bottom_y)
    left_top = eval_fit(left_fit, top_y)
    right_top = eval_fit(right_fit, top_y)

    bottom_width = right_bottom - left_bottom
    top_width = right_top - left_top
    print(f"BEV Width Bottom: {bottom_width:.1f}px | Top: {top_width:.1f}px")

    y_eval = np.max(ploty)
    left_x = eval_fit(left_fit, y_eval)
    right_x = eval_fit(right_fit, y_eval)
    lane_center = (left_x + right_x) / 2
    vehicle_center = frame.shape[1] / 2
    offset = vehicle_center - lane_center

    lane_center_fit = (left_fit + right_fit) / 2
    slope = 2 * lane_center_fit[0] * y_eval + lane_center_fit[1]
    yaw_angle = np.arctan(slope)
    yaw_deg = np.degrees(yaw_angle)
    smooth_yaw = kf_yaw.update(yaw_deg)
    print(f"Yaw Angle: {smooth_yaw:.3f} deg")

    ym_per_pix = 30 / 720
    lane_width_px = right_x - left_x
    xm_per_pix = 3.7 / 650
    if lane_width_px < 200 or lane_width_px > 700:
        continue

    left_fit_m = np.polyfit(
        ploty * ym_per_pix,
        eval_fit(left_fit, ploty) * xm_per_pix,
        2,
    )
    right_fit_m = np.polyfit(
        ploty * ym_per_pix,
        eval_fit(right_fit, ploty) * xm_per_pix,
        2,
    )

    y_eval_m = np.max(ploty) * ym_per_pix
    left_f_prime = 2 * left_fit_m[0] * y_eval_m + left_fit_m[1]
    left_f_dprime = 2 * left_fit_m[0]
    left_kappa = left_f_dprime / ((1 + left_f_prime**2) ** 1.5)

    right_f_prime = 2 * right_fit_m[0] * y_eval_m + right_fit_m[1]
    right_f_dprime = 2 * right_fit_m[0]
    right_kappa = right_f_dprime / ((1 + right_f_prime**2) ** 1.5)

    avg_kappa = (left_kappa + right_kappa) / 2.0
    smooth_kappa = kf_kappa.update(avg_kappa)

    offset_meters = offset * xm_per_pix
    smooth_offset = kf_offset.update(offset_meters)

    now = time.perf_counter()
    control_dt = now - last_control_time
    last_control_time = now
    steering_error = steering_error_from_lane(smooth_offset, smooth_yaw)
    steering_normalized = steering_pid.update(steering_error, control_dt)
    steering_deg = steering_normalized * STEERING_LIMIT_DEG

    cv.putText(lane_output, f"Offset: {smooth_offset:.2f} m", (50, 50),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(lane_output, f"Yaw Angle: {smooth_yaw:.2f} deg", (50, 75),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(lane_output, f"Left Curvature: {left_kappa:.5f} 1/m", (50, 100),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(lane_output, f"Right Curvature: {right_kappa:.5f} 1/m", (50, 125),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(lane_output, f"Avg: {smooth_kappa:.5f} 1/m", (50, 150),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    cv.putText(lane_output, f"Steering: {steering_deg:+.1f} deg", (50, 175),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    cv.line(lane_output, (int(vehicle_center), 0),
            (int(vehicle_center), lane_output.shape[0]), (255, 255, 0), 2)
    cv.line(lane_output, (int(lane_center), 0),
            (int(lane_center), lane_output.shape[0]), (0, 255, 255), 2)

    cv.imshow("Frame", frame)
    cv.imshow("Edges", edge)
    cv.imshow("ROI", masked)
    cv.imshow("Bird Eye", bird_eye)
    cv.imshow("Lane Detection", lane_output)

    print(f"Offset: {smooth_offset:.3f} m")
    print(
        f"Steering error: {steering_error:.3f}   "
        f"Command: {steering_normalized:+.3f} normalized / {steering_deg:+.2f} deg"
    )
    print(
        f"Left kappa: {left_kappa:.5f} 1/m   "
        f"Right kappa: {right_kappa:.5f} 1/m   "
        f"Avg kappa: {smooth_kappa:.5f} 1/m"
    )
    print("")

    if cv.waitKey(20) & 0xFF == ord("d"):
        break

cap.release()
cv.destroyAllWindows()
