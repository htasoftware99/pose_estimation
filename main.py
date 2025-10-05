# data: https://www.kaggle.com/datasets/pashupatigupta/human-keypoints-tracking-dataset?select=squat_test1.avi
import cv2  
import mediapipe as mp 
import numpy as np 

# helper function to calculate angle
def calculate_angle(a, b, c):  # a = (x, y)
    """
    Calculates the angle between three points in degrees
    """
    a = np.array(a)
    b = np.array(b)
    c = np.array(c)

    radians = np.arctan2(c[1] - b[1], c[0] - b[0]) - np.arctan2(a[1] - b[1], a[0] - b[0])
    angle = np.abs(radians * 180 / np.pi)

    if angle > 180.0:
        angle = 360 - angle
    
    return angle

# define mediapipe modules
mp_drawing = mp.solutions.drawing_utils  # drawing utilities for video or image
mp_pose = mp.solutions.pose  # pose estimation module

# load the video file
cap = cv2.VideoCapture("squat_test1.avi")

# rule-based pose estimation logic
counter = 0  # squat counter
stage = None  # down or up stage indicator

def classify_pose(knee_angle):
    """
    Classifies pose based on the knee angle
    """

    if knee_angle < 100:
        return "Squatting"
    elif 100 <= knee_angle <= 160:
        return "Lunging"
    else:
        return "Standing"

# print(calculate_angle((1,1), (0,0),(1,0)))
# print(classify_pose(150))

# create pose module and combine everything
with mp_pose.Pose(min_detection_confidence=0.5, min_tracking_confidence=0.5) as pose:
    while cap.isOpened():  # while the video is open or available
        ret, frame = cap.read()
        if not ret:  # if the video is finished, exit the while loop
            break

        # convert image to RGB format (for MediaPipe)
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        image.flags.writeable = False

        # perform pose estimation
        results = pose.process(image)

        # convert back to BGR (for OpenCV visualization)
        image.flags.writeable = True
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        try:
            landmarks = results.pose_landmarks.landmark

            # right hip, knee, and ankle
            hip = [landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].x,
                   landmarks[mp_pose.PoseLandmark.RIGHT_HIP.value].y]  # (x, y)
            knee = [landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].x,
                    landmarks[mp_pose.PoseLandmark.RIGHT_KNEE.value].y] 
            ankle = [landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].x,
                     landmarks[mp_pose.PoseLandmark.RIGHT_ANKLE.value].y]
            
            # calculate knee angle
            angle = calculate_angle(hip, knee, ankle)

            # classify the pose
            current_pose = classify_pose(angle)

            # squat counter logic
            if angle < 90:
                stage = "down"
            if angle > 160 and stage == "down":
                stage = "up"
                counter += 1

            # display info on the screen
            cv2.putText(image, f"Knee angle: {int(angle)}", (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255,255,255), 2)
            cv2.putText(image, f"Squat count: {counter}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 3)
            cv2.putText(image, f"Pose: {current_pose}", (10, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,255), 2)
        except:
            pass

        # draw keypoints and connections
        if results.pose_landmarks:
            mp_drawing.draw_landmarks(
                image,
                results.pose_landmarks,
                mp_pose.POSE_CONNECTIONS,
                mp_drawing.DrawingSpec(color=(0,255,0), thickness=2, circle_radius=2),
                mp_drawing.DrawingSpec(color=(255,0,0), thickness=2, circle_radius=2)
            )
        cv2.imshow("Squat Counter with Pose Classifier", image)

        if cv2.waitKey(10) & 0xFF == ord("q"):
            break

# release resources
cap.release()
cv2.destroyAllWindows()