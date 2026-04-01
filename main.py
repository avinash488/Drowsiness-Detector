import math
import threading
import cv2
import mediapipe as mp

# winsound works on Windows for a simple beep alert.
# On Mac/Linux, the visual alert will still work even if winsound is unavailable.
try:
    import winsound
except ImportError:
    winsound = None


# -----------------------------
# Landmark index definitions
# -----------------------------
# These points are used to measure eye opening and mouth opening.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 13, 14, 291, 78, 308]


# -----------------------------
# Detection thresholds
# -----------------------------
# EAR = Eye Aspect Ratio
# MAR = Mouth Aspect Ratio
EAR_THRESHOLD = 0.41
CLOSED_FRAMES_THRESHOLD = 20
MAR_THRESHOLD = 0.50
YAWN_FRAMES_THRESHOLD = 15

mp_face_mesh = mp.solutions.face_mesh
alarm_playing = False


# -----------------------------
# Alarm functions
# -----------------------------
def play_alarm():
    """
    Play a simple beep sound once.
    Uses a flag so multiple alarm threads do not overlap badly.
    """
    global alarm_playing

    if alarm_playing:
        return

    alarm_playing = True
    try:
        if winsound:
            winsound.Beep(1200, 700)
    finally:
        alarm_playing = False


def trigger_alarm():
    """
    Start alarm in a separate thread so the video loop does not freeze.
    """
    if winsound:
        threading.Thread(target=play_alarm, daemon=True).start()


# -----------------------------
# Utility functions
# -----------------------------
def get_point(landmarks, index, width, height):
    """
    Convert a normalized MediaPipe landmark into pixel coordinates.
    """
    x = int(landmarks[index].x * width)
    y = int(landmarks[index].y * height)
    return (x, y)


def euclidean_distance(p1, p2):
    """
    Return the straight-line distance between two 2D points.
    """
    return math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)


def eye_aspect_ratio(landmarks, eye_indices, width, height):
    """
    Calculate Eye Aspect Ratio (EAR).

    Formula idea:
    - Measure two vertical distances in the eye
    - Measure one horizontal distance
    - Compare them to estimate whether the eye is open or closed
    """
    p1 = get_point(landmarks, eye_indices[0], width, height)
    p2 = get_point(landmarks, eye_indices[1], width, height)
    p3 = get_point(landmarks, eye_indices[2], width, height)
    p4 = get_point(landmarks, eye_indices[3], width, height)
    p5 = get_point(landmarks, eye_indices[4], width, height)
    p6 = get_point(landmarks, eye_indices[5], width, height)

    vertical_1 = euclidean_distance(p2, p5)
    vertical_2 = euclidean_distance(p3, p6)
    horizontal = euclidean_distance(p1, p4)

    if horizontal == 0:
        return 0.0

    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def mouth_aspect_ratio(landmarks, mouth_indices, width, height):
    """
    Calculate Mouth Aspect Ratio (MAR-like value).

    We compare mouth opening height with mouth width to estimate yawning.
    """
    p1 = get_point(landmarks, mouth_indices[0], width, height)
    p2 = get_point(landmarks, mouth_indices[1], width, height)
    p3 = get_point(landmarks, mouth_indices[2], width, height)
    p4 = get_point(landmarks, mouth_indices[3], width, height)
    p5 = get_point(landmarks, mouth_indices[4], width, height)
    p6 = get_point(landmarks, mouth_indices[5], width, height)

    vertical = euclidean_distance(p2, p3)
    horizontal = euclidean_distance(p1, p4)
    lip_width = euclidean_distance(p5, p6)

    base = max(horizontal, lip_width)
    if base == 0:
        return 0.0

    return vertical / base


# -----------------------------
# Main application
# -----------------------------
def main():
    # Open the default webcam.
    cap = cv2.VideoCapture(1)

    # Counters used for time-based decisions.
    closed_frames = 0
    yawn_frames = 0
    yawn_count = 0
    yawn_active = False

    if not cap.isOpened():
        print("Could not open webcam.")
        return

    # Start MediaPipe Face Mesh.
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:

        while True:
            success, frame = cap.read()
            if not success:
                print("Could not read frame from webcam.")
                break

            # Flip for a mirror-like view.
            frame = cv2.flip(frame, 1)

            # MediaPipe expects RGB input.
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = face_mesh.process(rgb)

            # Default state
            status = "AWAKE"
            status_color = (0, 200, 0)

            if results.multi_face_landmarks:
                h, w, _ = frame.shape

                for face_landmarks in results.multi_face_landmarks:
                    landmarks = face_landmarks.landmark

                    # Calculate EAR for both eyes, then average them.
                    left_ear = eye_aspect_ratio(landmarks, LEFT_EYE, w, h)
                    right_ear = eye_aspect_ratio(landmarks, RIGHT_EYE, w, h)
                    ear = (left_ear + right_ear) / 2.0

                    # Calculate MAR-like mouth opening value.
                    mar = mouth_aspect_ratio(landmarks, MOUTH, w, h)

                    # Draw eye landmarks.
                    for idx in LEFT_EYE + RIGHT_EYE:
                        x, y = get_point(landmarks, idx, w, h)
                        cv2.circle(frame, (x, y), 2, (0, 255, 0), -1)

                    # Draw mouth landmarks.
                    for idx in MOUTH:
                        x, y = get_point(landmarks, idx, w, h)
                        cv2.circle(frame, (x, y), 2, (255, 200, 0), -1)

                    # -----------------------------
                    # Drowsiness logic
                    # -----------------------------
                    # If EAR stays low for several frames, treat it as eye closure.
                    if ear < EAR_THRESHOLD:
                        closed_frames += 1
                    else:
                        closed_frames = 0

                    # -----------------------------
                    # Yawn logic
                    # -----------------------------
                    # If mouth remains widely open for enough frames,
                    # count it as one yawn.
                    if mar > MAR_THRESHOLD:
                        yawn_frames += 1

                        if yawn_frames >= YAWN_FRAMES_THRESHOLD and not yawn_active:
                            yawn_count += 1
                            yawn_active = True
                    else:
                        yawn_frames = 0
                        yawn_active = False

                    # -----------------------------
                    # Decide current status
                    # -----------------------------
                    if closed_frames > CLOSED_FRAMES_THRESHOLD:
                        status = "DROWSINESS ALERT!"
                        status_color = (0, 0, 255)
                        trigger_alarm()
                    elif yawn_frames > YAWN_FRAMES_THRESHOLD:
                        status = "YAWNING"
                        status_color = (0, 165, 255)
                    elif closed_frames > 0:
                        status = "EYES CLOSED"
                        status_color = (0, 255, 255)

                    # -----------------------------
                    # Show values and status
                    # -----------------------------
                    cv2.putText(
                        frame, f"EAR: {ear:.2f}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2
                    )
                    cv2.putText(
                        frame, f"MAR: {mar:.2f}", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2
                    )
                    cv2.putText(
                        frame, f"Closed Frames: {closed_frames}", (20, 110),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 0), 2
                    )
                    cv2.putText(
                        frame, f"Yawn Frames: {yawn_frames}", (20, 145),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 0), 2
                    )
                    cv2.putText(
                        frame, f"Yawns: {yawn_count}", (20, 180),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 200, 0), 2
                    )
                    cv2.putText(
                        frame, status, (20, 220),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, status_color, 3
                    )

            else:
                cv2.putText(
                    frame, "Face not detected", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 165, 255), 2
                )

            cv2.imshow("Drowsiness + Yawn Detector", frame)

            # Press ESC to close.
            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
