import sys
import cv2 as cv
import csv
import numpy as np

import mediapipe as mp

from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import *

model_path = "hand_landmarker.task"
csv_path = "landmarks.csv"
csvdata = []

#setup mediapipe settings
base_options = mp.tasks.BaseOptions
hand_marker = mp.tasks.vision.HandLandmarker
running_mode = mp.tasks.vision.RunningMode
hand_result = mp.tasks.vision.HandLandmarkerResult
connections = mp.tasks.vision.HandLandmarksConnections
hand_drawn = mp.tasks.vision.drawing_utils
drawing_styles = mp.tasks.vision.drawing_styles
num_hands = 2
options = mp.tasks.vision.HandLandmarkerOptions

margin = 10
size = 1
thickness = 1
colour = (255,255,255)
time = 0

# temp detection 
latest_result = None

def print_result(result, output_image, timestamp_ms):
    global latest_result
    global frame_num
    global csv_data
    latest_result = result
    for idx, landmark in enumerate(result.hand_landmarks):
        print(f"{result.hand_landmarks(idx).name}: (x: {landmark.x}, y: {landmark.y}, z: {landmark.z})")
        csv_data.append([timestamp_ms, result.hand_landmarks[idx].name, landmark.x, landmark.y, landmark.z])

    print("\n")
    print('frame', frame_num)


options = options(base_options = base_options(model_asset_path=model_path),
                                       num_hands=2,
                                       running_mode=running_mode.LIVE_STREAM,
                                       result_callback=print_result)

def image(frame):
    return mp.Image(image_format = mp.ImageFormat.SRGB, data=frame)

def draw_model(image, hand_result):
    print(hand_result)
    
    # Handle case where no hands detected
    if not hand_result.hand_landmarks:
        return image.numpy_view()
    
    landmarks_list = hand_result.hand_landmarks
    side_list = hand_result.handedness
    result_image = np.copy(image.numpy_view())

    for points in range(len(landmarks_list)):
        landmarks = landmarks_list[points]
        side = side_list[points]

        hand_drawn.draw_landmarks(result_image,
                                 landmarks,
                                 connections.HAND_CONNECTIONS,
                                 drawing_styles.get_default_hand_landmarks_style(),
                                 drawing_styles.get_default_hand_connections_style())
    
    height, width, _ = result_image.shape
    
    # Get coordinates from first hand for text placement
    if landmarks_list:
        x_coords = [landmark.x for landmark in landmarks_list[0]]
        y_coords = [landmark.y for landmark in landmarks_list[0]]
        text_x = int(min(x_coords) * width)
        text_y = int(min(y_coords) * height) - 10

    
    return result_image

# open cam
cam = cv.VideoCapture(1)

frame_num = 0

with hand_marker.create_from_options(options) as landmarker:
    with open('landmarks.csv', mode = 'w', newline = '') as csv_file:
    
        while True:
            ret, frame = cam.read()

            if ret == False:
                print('failure to read')
                break
                  
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

            # Send frame for async detection
            landmarker.detect_async(mp_image, frame_num)

            # Draw landmarks if results are available
            if latest_result is not None:
                result_image = draw_model(mp_image, latest_result)
                cv.imshow("HandCam", result_image)



            else:
                # Display original frame while waiting for first result
                cv.imshow("HandCam", frame)

            
            frame_num += 1
            if cv.waitKey(1) == ord('q'):
                break
               
cam.release()
cv.destroyAllWindows()


