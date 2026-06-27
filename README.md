# Lane Keep Assist System using Classical Computer Vision

<div align="center">

# 🚗 Lane Keep Assist System (LKAS)

*A real-time lane detection and steering assistance system using classical computer vision techniques.*

</div>

---

## 📌 Overview

This project implements a **Lane Keep Assist System (LKAS)** using traditional computer vision techniques without deep learning. The system detects lane boundaries, estimates lane curvature, predicts missing lane segments, and generates steering commands for autonomous lane keeping.

The objective is to develop a **low-cost, real-time ADAS solution** suitable for embedded systems and edge devices.

---

## ✨ Features

* Real-time lane detection
* Perspective (Bird's Eye) transformation
* Sliding window lane tracking
* Polynomial lane fitting
* Confidence-based lane reconstruction
* Missing lane prediction
* Kalman filtering for smoothing
* PID steering control
* Lane curvature estimation
* Vehicle offset calculation
* Real-time visualization

---

## 🛠️ Technologies Used

* Python
* OpenCV
* NumPy
* SciPy
* Matplotlib
* FilterPy (Kalman Filter)
* PID Controller

---

## ⚙️ Pipeline

1. Capture video frame.
2. Apply color and edge thresholding.
3. Perform perspective transformation.
4. Detect lane pixels using sliding windows.
5. Fit second-order polynomials.
6. Predict missing lane sections.
7. Smooth lane estimates using Kalman Filter.
8. Calculate lane center and vehicle offset.
9. Generate steering command using PID controller.
10. Display lane visualization.

---

## 🧠 Lane Reconstruction

When lane markings become partially invisible due to:

* Shadows
* Worn paint
* Occlusion
* Lighting conditions

The system predicts the missing lane points using:

* Previous frame information
* Polynomial fitting
* Confidence weighting

This improves lane continuity and tracking stability.

---

## 📐 Mathematical Model

Polynomial fitting:

```math
x = Ay^2 + By + C
```

Lane center:

```math
Center = (x_left + x_right)/2
```

Error:

```math
Error = ImageCenter - LaneCenter
```

PID steering:

```math
u(t) = K_p e(t) + K_i \int e(t)dt + K_d \frac{de(t)}{dt}
```

---

## 🚘 Steering Control

The PID controller minimizes the lateral error between the vehicle center and the lane center.

* **Proportional:** Corrects present error.
* **Integral:** Eliminates accumulated error.
* **Derivative:** Reduces oscillation.

---

## 📊 Performance

| Metric            | Result       |
| ----------------- | ------------ |
| FPS               | 25–40        |
| Resolution        | 720p         |
| Detection Method  | Classical CV |
| Real-Time         | Yes          |
| GPU Required      | No           |
| Embedded Friendly | Yes          |

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/yourusername/lane-keep-assist.git
cd lane-keep-assist
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the project:

```bash
python main.py
```

---

## 📷 Results

Add screenshots here:

```text
results/
├── lane_detection.png
├── bird_eye_view.png
├── steering_output.png
```

---

## 📚 Research Motivation

Deep learning-based lane detection methods often require:

* Large datasets
* GPU acceleration
* High computational resources

This project demonstrates that robust lane detection can still be achieved using carefully designed classical computer vision techniques, making it suitable for low-cost ADAS systems.

---

## 🔬 Future Work

* CUDA acceleration
* ROS integration
* Jetson Orin deployment
* Sensor fusion
* Deep learning comparison
* CARLA simulator testing / IPG Carmaker integration

---

## 👨‍💻 Author

**Bharti Tiwari**
B.Tech Computer Science Engineering
Specialization: Artificial Intelligence & Machine Learning

---

## 📄 License

This project is licensed under the MIT License.

---

## ⭐ Support

If you found this project useful, please consider giving it a star on GitHub.

```bash
⭐ Star this repository
🍴 Fork the project
🐛 Report issues
```
