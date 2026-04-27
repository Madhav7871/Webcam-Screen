# Virtual Painter 🎨

A computer vision-based virtual whiteboard application that allows you to draw on your screen using hand gestures. Built with Python, OpenCV, and Google's MediaPipe, this project tracks your hand landmarks in real-time to simulate a digital canvas.

It features a built-in stabilization system that ignores minor hand shakes, resulting in a much smoother writing and drawing experience.

## ✨ Features

* **Gesture-Based Drawing:** Use your index finger to draw on the screen in red ink.
* **Intuitive Eraser:** Open your entire hand (all five fingers up) to activate the eraser tool and clear mistakes.
* **Anti-Jitter Stabilization:** * Implements a smoothing algorithm using exponential moving averages.
  * Utilizes a minimum movement threshold to prevent micro-jitters when your hand is relatively still.
* **Real-time Rendering:** Merges your drawing canvas seamlessly with your live webcam feed.

## 🛠️ Prerequisites

Before you begin, ensure you have Python 3.x installed on your system. You will also need to install the following dependencies:

* `opencv-python` (cv2)
* `numpy`
* `mediapipe`

## 📦 Installation

1. Clone this repository to your local machine:
   ```bash
   git clone [https://github.com/yourusername/virtual-painter.git](https://github.com/yourusername/virtual-painter.git)
   cd virtual-painter
