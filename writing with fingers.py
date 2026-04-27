import cv2
import numpy as np
import mediapipe as mp
import math

class VirtualPainter:
    """
    An improved virtual whiteboard that ignores minor hand shakes for smoother writing.

    Features:
    - Draw with the index finger in red.
    - Erase by opening all five fingers.
    - Stabilized drawing using a movement threshold and coordinate smoothing.
    """

    def __init__(self):
        # Initialize camera
        self.cap = cv2.VideoCapture(0)
        if not self.cap.isOpened():
            raise IOError("Cannot open webcam")
        self.cap.set(3, 1280)  # Set width
        self.cap.set(4, 720)   # Set height

        # Initialize MediaPipe Hands
        self.mp_hands = mp.solutions.hands
        self.hands = self.mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.8, min_tracking_confidence=0.5)
        self.mp_draw = mp.solutions.drawing_utils

        # --- Drawing Variables ---
        self.pen_color = (0, 0, 255)  # Fixed Red color
        self.brush_thickness = 8
        self.eraser_thickness = 100
        self.canvas = None

        # --- Smoothing & Jitter Control ---
        self.x_prev, self.y_prev = 0, 0
        self.smoothed_x, self.smoothed_y = 0, 0
        self.smoothing_factor = 0.2  # Increased smoothing (lower value)
        self.min_draw_distance = 8   # The minimum distance the finger must move to draw

    def calculate_distance(self, p1, p2):
        """Calculates the Euclidean distance between two points."""
        return math.hypot(p2[0] - p1[0], p2[1] - p1[1])

    def find_hand_landmarks(self, frame):
        """Processes a frame to find hand landmarks and draws them."""
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.hands.process(rgb_frame)
        
        lmList = []
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                self.mp_draw.draw_landmarks(frame, hand_landmarks, self.mp_hands.HAND_CONNECTIONS)
                h, w, _ = frame.shape
                for lm in hand_landmarks.landmark:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lmList.append((cx, cy))
        return lmList

    def count_up_fingers(self, lmList):
        """Counts how many fingers are pointing up."""
        if not lmList:
            return []
            
        tip_ids = [4, 8, 12, 16, 20]
        fingers_up = []

        # Thumb
        if lmList[tip_ids[0]][0] < lmList[tip_ids[0] - 1][0]:
            fingers_up.append(1)
        else:
            fingers_up.append(0)
            
        # Other four fingers
        for i in range(1, 5):
            if lmList[tip_ids[i]][1] < lmList[tip_ids[i] - 2][1]:
                fingers_up.append(1)
            else:
                fingers_up.append(0)
                
        return fingers_up

    def run(self):
        """Main application loop."""
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            
            frame = cv2.flip(frame, 1)

            if self.canvas is None:
                self.canvas = np.zeros_like(frame)

            lmList = self.find_hand_landmarks(frame)

            if lmList:
                fingers = self.count_up_fingers(lmList)
                num_fingers_up = sum(fingers)
                
                x1, y1 = lmList[8] # Index finger tip raw coordinates

                # Apply smoothing to the cursor position
                if self.smoothed_x == 0 and self.smoothed_y == 0:
                    self.smoothed_x, self.smoothed_y = x1, y1
                else:
                    self.smoothed_x = self.smoothed_x + self.smoothing_factor * (x1 - self.smoothed_x)
                    self.smoothed_y = self.smoothed_y + self.smoothing_factor * (y1 - self.smoothed_y)
                
                sx, sy = int(self.smoothed_x), int(self.smoothed_y)

                # --- Mode Switching ---
                # 1. Eraser Mode (All 5 fingers are up)
                if num_fingers_up == 5:
                    self.x_prev, self.y_prev = 0, 0
                    cv2.circle(frame, (sx, sy), self.eraser_thickness // 2, (150, 150, 150), cv2.FILLED)
                    cv2.circle(self.canvas, (sx, sy), self.eraser_thickness // 2, (0, 0, 0), -1)

                # 2. Drawing Mode (Only Index finger is up)
                elif fingers[1] and num_fingers_up == 1:
                    # Show the cursor tip
                    cv2.circle(frame, (sx, sy), self.brush_thickness, self.pen_color, cv2.FILLED)
                    
                    if self.x_prev == 0 and self.y_prev == 0:
                        self.x_prev, self.y_prev = sx, sy

                    # Calculate distance from the last drawn point
                    dist = self.calculate_distance((self.x_prev, self.y_prev), (sx, sy))
                    
                    # --- THE KEY IMPROVEMENT ---
                    # Only draw if the finger has moved more than the minimum distance
                    if dist > self.min_draw_distance:
                        cv2.line(self.canvas, (self.x_prev, self.y_prev), (sx, sy), self.pen_color, self.brush_thickness)
                        self.x_prev, self.y_prev = sx, sy

                # 3. Idle Mode (Lift the pen)
                else:
                    self.x_prev, self.y_prev = 0, 0

            # --- Merge the canvas and the frame for display ---
            gray_canvas = cv2.cvtColor(self.canvas, cv2.COLOR_BGR2GRAY)
            _, inv_mask = cv2.threshold(gray_canvas, 20, 255, cv2.THRESH_BINARY_INV)
            inv_mask = cv2.cvtColor(inv_mask, cv2.COLOR_GRAY2BGR)

            frame = cv2.bitwise_and(frame, inv_mask)
            frame = cv2.bitwise_or(frame, self.canvas)
            
            cv2.imshow("Virtual Whiteboard", frame)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        self.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    painter = VirtualPainter()
    painter.run()