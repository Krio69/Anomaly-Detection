import mediapipe as mp
import cv2

# Initialize MediaPipe Pose
mp_pose = mp.solutions.pose
mp_drawing = mp.solutions.drawing_utils
mp_drawing_styles = mp.solutions.drawing_styles

# We create the estimator here
pose_estimator = mp_pose.Pose(
    static_image_mode=False,
    model_complexity=0, # Complexity 0 is FASTEST for 4GB RAM
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)

def get_skeleton(frame):
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = pose_estimator.process(frame_rgb)
    return results

def draw_skeleton(frame, results):
    if results and results.pose_landmarks:
        mp_drawing.draw_landmarks(
            frame,
            results.pose_landmarks,
            mp_pose.POSE_CONNECTIONS,
            landmark_drawing_spec=mp_drawing_styles.get_default_pose_landmarks_style()
        )
    return frame