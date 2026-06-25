import cv2
import mediapipe as mp
import numpy as np

from mediapipe.tasks import python
from mediapipe.tasks.python import vision


# ==================================================
# HAND CONNECTIONS
# ==================================================

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (5,9),(9,10),(10,11),(11,12),
    (9,13),(13,14),(14,15),(15,16),
    (13,17),(17,18),(18,19),(19,20),
    (0,17)
]


# ==================================================
# POSE CONNECTIONS
# ==================================================

POSE_CONNECTIONS = [
    (0,1),(1,2),(2,3),
    (0,4),(4,5),(5,6),

    (11,12),

    (11,13),
    (13,15),

    (12,14),
    (14,16),

    (11,23),
    (12,24),
    (23,24),

    (23,25),
    (25,27),
    (27,31),

    (24,26),
    (26,28),
    (28,32)
]


# ==================================================
# FACE CONNECTIONS
# ==================================================

FACE_CONNECTIONS = [
    (33,133),
    (133,159),
    (159,145),
    (145,33),

    (362,263),
    (263,386),
    (386,374),
    (374,362),

    (61,146),
    (146,91),
    (91,181),
    (181,84),
    (84,17),
    (17,314),
    (314,405),
    (405,321),
    (321,375),
    (375,291),

    (1,4),
    (4,5),
    (5,195)
]


# ==================================================
# PRAKTIKUM 1A
# HAND LANDMARK
# ==================================================

def hand_landmark():

    base_options = python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                for idx, lm in enumerate(hand_landmarks):

                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    cv2.circle(
                        frame,
                        (x, y),
                        4,
                        (0,255,0),
                        -1
                    )

                    cv2.putText(
                        frame,
                        str(idx),
                        (x+5, y-5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0,0,255),
                        1
                    )

        cv2.imshow("Hand Landmarker", frame)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================================
# PRAKTIKUM 1B
# HAND SKELETON
# ==================================================

def hand_skeleton():

    base_options = python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame, 1)

        h, w, _ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                for start, end in HAND_CONNECTIONS:

                    p1 = hand_landmarks[start]
                    p2 = hand_landmarks[end]

                    x1 = int(p1.x * w)
                    y1 = int(p1.y * h)

                    x2 = int(p2.x * w)
                    y2 = int(p2.y * h)

                    cv2.line(
                        frame,
                        (x1,y1),
                        (x2,y2),
                        (255,0,0),
                        2
                    )

                for idx, lm in enumerate(hand_landmarks):

                    x = int(lm.x * w)
                    y = int(lm.y * h)

                    cv2.circle(
                        frame,
                        (x,y),
                        5,
                        (0,255,0),
                        -1
                    )

                    cv2.putText(
                        frame,
                        str(idx),
                        (x+5,y-5),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.4,
                        (0,0,255),
                        1
                    )

        cv2.imshow(
            "Hand Landmarker - MediaPipe Tasks",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================================
# PRAKTIKUM 2
# POSE DETECTION
# ==================================================

def pose_detection():

    base_options = python.BaseOptions(
        model_asset_path="pose_landmarker.task"
    )

    options = vision.PoseLandmarkerOptions(
        base_options=base_options
    )

    detector = vision.PoseLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame,1)

        h,w,_ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if result.pose_landmarks:

            pose_landmarks = result.pose_landmarks[0]

            for start,end in POSE_CONNECTIONS:

                p1 = pose_landmarks[start]
                p2 = pose_landmarks[end]

                cv2.line(
                    frame,
                    (int(p1.x*w), int(p1.y*h)),
                    (int(p2.x*w), int(p2.y*h)),
                    (255,0,0),
                    2
                )

            for idx,lm in enumerate(pose_landmarks):

                x = int(lm.x*w)
                y = int(lm.y*h)

                cv2.circle(
                    frame,
                    (x,y),
                    5,
                    (0,255,0),
                    -1
                )

                cv2.putText(
                    frame,
                    str(idx),
                    (x+5,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (0,0,255),
                    1
                )

        cv2.imshow(
            "Pose Landmarker - MediaPipe Tasks",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================================
# PRAKTIKUM 3
# FACE MESH
# ==================================================

def face_mesh():

    base_options = python.BaseOptions(
        model_asset_path="face_landmarker.task"
    )

    options = vision.FaceLandmarkerOptions(
        base_options=base_options,
        num_faces=1,
        output_face_blendshapes=False,
        output_facial_transformation_matrixes=False
    )

    detector = vision.FaceLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(0)

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        frame = cv2.flip(frame,1)

        h,w,_ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if result.face_landmarks:

            face_landmarks = result.face_landmarks[0]

            for start,end in FACE_CONNECTIONS:

                p1 = face_landmarks[start]
                p2 = face_landmarks[end]

                cv2.line(
                    frame,
                    (int(p1.x*w), int(p1.y*h)),
                    (int(p2.x*w), int(p2.y*h)),
                    (255,0,0),
                    2
                )

            for lm in face_landmarks:

                x = int(lm.x*w)
                y = int(lm.y*h)

                cv2.circle(
                    frame,
                    (x,y),
                    1,
                    (0,255,0),
                    -1
                )

            important_points = [
                1,
                33,133,
                362,263,
                61,291,
                13,14
            ]

            for idx in important_points:

                lm = face_landmarks[idx]

                x = int(lm.x*w)
                y = int(lm.y*h)

                cv2.putText(
                    frame,
                    str(idx),
                    (x+5,y-5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.3,
                    (0,0,255),
                    1
                )

        cv2.imshow(
            "Face Landmarker - MediaPipe Tasks",
            frame
        )

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================================
# DATASET GAMBAR
# ==================================================

def image_detection():

    base_options = python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    image = mp.Image.create_from_file(
        "dataset/gambar/girl.jpg"
    )

    result = detector.detect(image)

    annotated = image.numpy_view().copy()

    h,w,_ = annotated.shape

    if result.hand_landmarks:

        for hand_idx, hand_landmarks in enumerate(result.hand_landmarks):

            handedness = result.handedness[hand_idx][0].category_name

            xs = [lm.x for lm in hand_landmarks]
            ys = [lm.y for lm in hand_landmarks]

            xmin = int(min(xs)*w)
            ymin = int(min(ys)*h)

            cv2.putText(
                annotated,
                handedness,
                (xmin,ymin-10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (255,0,255),
                2
            )

            for start,end in HAND_CONNECTIONS:

                p1 = hand_landmarks[start]
                p2 = hand_landmarks[end]

                cv2.line(
                    annotated,
                    (int(p1.x*w), int(p1.y*h)),
                    (int(p2.x*w), int(p2.y*h)),
                    (255,0,0),
                    2
                )

            for idx,lm in enumerate(hand_landmarks):

                x = int(lm.x*w)
                y = int(lm.y*h)

                cv2.circle(
                    annotated,
                    (x,y),
                    1,
                    (0,255,0),
                    -1
                )

                print(
                    f"Tangan {hand_idx+1} | "
                    f"Landmark {idx}: "
                    f"x={lm.x:.3f}, "
                    f"y={lm.y:.3f}, "
                    f"z={lm.z:.3f}"
                )

    cv2.imwrite(
        "hasil_hand_landmark.jpg",
        annotated
    )

    cv2.imshow(
        "Hand Landmark Result",
        annotated
    )

    cv2.waitKey(0)
    cv2.destroyAllWindows()


# ==================================================
# DATASET VIDEO
# ==================================================

def video_detection():

    base_options = python.BaseOptions(
        model_asset_path="hand_landmarker.task"
    )

    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        num_hands=2
    )

    detector = vision.HandLandmarker.create_from_options(
        options
    )

    cap = cv2.VideoCapture(
        "dataset/video/hand.mp4"
    )

    while cap.isOpened():

        ret, frame = cap.read()

        if not ret:
            break

        h,w,_ = frame.shape

        rgb = cv2.cvtColor(
            frame,
            cv2.COLOR_BGR2RGB
        )

        mp_image = mp.Image(
            image_format=mp.ImageFormat.SRGB,
            data=rgb
        )

        result = detector.detect(mp_image)

        if result.hand_landmarks:

            for hand_landmarks in result.hand_landmarks:

                for start,end in HAND_CONNECTIONS:

                    p1 = hand_landmarks[start]
                    p2 = hand_landmarks[end]

                    cv2.line(
                        frame,
                        (int(p1.x*w), int(p1.y*h)),
                        (int(p2.x*w), int(p2.y*h)),
                        (255,0,0),
                        1
                    )

                for lm in hand_landmarks:

                    x = int(lm.x*w)
                    y = int(lm.y*h)

                    cv2.circle(
                        frame,
                        (x,y),
                        2,
                        (0,255,0),
                        -1
                    )

        cv2.imshow(
            "Hand Landmarker Video",
            frame
        )

        if cv2.waitKey(25) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


# ==================================================
# MENU
# ==================================================

while True:

    print("\n===== MEDIAPIPE PRAKTIKUM =====")
    print("1. Hand Landmark")
    print("2. Hand Skeleton")
    print("3. Pose Detection")
    print("4. Face Mesh")
    print("5. Dataset Gambar")
    print("6. Dataset Video")
    print("0. Keluar")

    pilih = input("Pilih menu : ")

    if pilih == "1":
        hand_landmark()

    elif pilih == "2":
        hand_skeleton()

    elif pilih == "3":
        pose_detection()

    elif pilih == "4":
        face_mesh()

    elif pilih == "5":
        image_detection()

    elif pilih == "6":
        video_detection()

    elif pilih == "0":
        break