import cv2
import numpy as np
import math


class HandDetector:

    def __init__(self):
        pass

    def find_gesture(self, frame):

        # Convert to HSV
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        # Skin color range
        lower_skin = np.array([0, 20, 70], dtype=np.uint8)
        upper_skin = np.array([20, 255, 255], dtype=np.uint8)

        mask = cv2.inRange(hsv, lower_skin, upper_skin)

        # Remove noise
        kernel = np.ones((5, 5), np.uint8)

        mask = cv2.erode(mask, kernel, iterations=1)
        mask = cv2.dilate(mask, kernel, iterations=2)
        mask = cv2.GaussianBlur(mask, (5, 5), 0)

        # Find contours
        contours, _ = cv2.findContours(
            mask,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        gesture = "No Hand"

        if contours:

            hand = max(contours, key=cv2.contourArea)

            if cv2.contourArea(hand) > 5000:

                cv2.drawContours(frame, [hand], -1, (0, 255, 0), 2)
                # Palm center
                M = cv2.moments(hand)

                if M["m00"] != 0:
                    cx = int(M["m10"] / M["m00"])
                    cy = int(M["m01"] / M["m00"])
                else:
                    cx, cy = 0, 0

                # Topmost point
                top = tuple(hand[hand[:, :, 1].argmin()][0])

                # Draw for debugging
                cv2.circle(frame, (cx, cy), 6, (255, 255, 0), -1)
                cv2.circle(frame, top, 6, (0, 255, 255), -1)

                # Convex Hull
                hull = cv2.convexHull(hand)
                cv2.drawContours(frame, [hull], -1, (255, 0, 0), 2)

                # Convexity defects
                hull_indices = cv2.convexHull(
                    hand,
                    returnPoints=False
                )

                finger_count = 0

                if hull_indices is not None and len(hull_indices) > 3:

                    defects = cv2.convexityDefects(
                        hand,
                        hull_indices
                    )

                    if defects is not None:

                        for i in range(defects.shape[0]):

                            d = np.array(defects[i]).flatten()

                            if len(d) != 4:
                                continue

                            s = int(d[0])
                            e = int(d[1])
                            f = int(d[2])
                            depth = int(d[3])

                            start = tuple(hand[s][0])
                            end = tuple(hand[e][0])
                            far = tuple(hand[f][0])

                            a = math.dist(start, end)
                            b = math.dist(start, far)
                            c = math.dist(end, far)

                            if b * c != 0:

                                angle = math.degrees(
                                    math.acos(
                                        max(
                                            -1,
                                            min(
                                                1,
                                                (b*b + c*c - a*a) /
                                                (2*b*c)
                                            )
                                        )
                                    )
                                )

                                if angle < 90 and depth > 10000:
                                    finger_count += 1

                                    cv2.circle(
                                        frame,
                                        far,
                                        8,
                                        (0, 0, 255),
                                        -1
                                    )

                # -------------------------------------------------
                # Determine fingers
                # -------------------------------------------------

                if finger_count == 0:

                    contour_area = cv2.contourArea(hand)
                    hull_area = cv2.contourArea(hull)

                    solidity = (
                        contour_area / hull_area
                        if hull_area != 0 else 1
                    )

                    x, y, w, h = cv2.boundingRect(hand)
                    aspect_ratio = h / float(w)

                    # One finger is usually taller and less solid
                    if aspect_ratio > 1.6 or solidity < 0.90:
                        fingers = 1
                    else:
                        fingers = 0

                else:
                    fingers = finger_count + 1

                # -------------------------------------------------
                # Gesture classification
                # -------------------------------------------------

                if fingers == 0:
                    gesture = "Fist"

                elif fingers == 1:

                    vertical = cy - top[1]
                    horizontal = abs(cx - top[0])

                    # Thumbs-up heuristic
                    if vertical > 140 and horizontal < 40:
                        gesture = "Thumbs Up"
                    else:
                        gesture = "One Finger"

                elif fingers == 2:
                    gesture = "Peace"

                elif fingers == 3:
                    gesture = "Three Fingers"

                elif fingers == 4:
                    gesture = "Four Fingers"

                else:
                    gesture = "High Five"

        cv2.putText(
            frame,
            gesture,
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.2,
            (0, 255, 0),
            3
        )

        return frame