"""
Register a new person for the Face Recognition Attendance System.
Run this script to capture face images via webcam and save them to the Images folder.
"""

import cv2
import os
import sys


def register():
    images_folder = "Images"
    if not os.path.exists(images_folder):
        os.makedirs(images_folder)

    face_cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    )

    name = input("Enter person's name: ").strip()
    rollno = input("Enter roll number: ").strip()

    if not name or not rollno:
        print("Name and roll number are required.")
        sys.exit(1)

    cap = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print("Error: Could not open camera.")
        sys.exit(1)

    img_count = 0
    target_count = 5

    print(f"\nRegistering '{name}' (Roll No: {rollno})")
    print(f"Press 'c' to capture a face image ({target_count} needed). Press 'q' to quit.\n")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame.")
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)

        for (x, y, w, h) in faces:
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        cv2.putText(
            frame,
            f"Captured: {img_count}/{target_count} | Press 'c' to capture, 'q' to quit",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        cv2.imshow("Register Face", frame)

        key = cv2.waitKey(1) & 0xFF

        if key == ord("c"):
            for (x, y, w, h) in faces:
                face_img = gray[y : y + h, x : x + w]
                face_resized = cv2.resize(face_img, (100, 100))
                img_count += 1
                filepath = os.path.join(
                    images_folder, f"{rollno}_{name}_{img_count}.jpg"
                )
                cv2.imwrite(filepath, face_resized)
                print(f"  Saved image {img_count}: {filepath}")

                if img_count >= target_count:
                    break

        if img_count >= target_count:
            print(f"\nSuccessfully captured {img_count} images for {name}!")
            break

        if key == ord("q"):
            print(f"\nRegistration cancelled. Captured {img_count} images.")
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    register()

