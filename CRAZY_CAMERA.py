import cv2 as cv
import csv
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.vision import *

model_path = r"C:\Users\jjm2g25\OneDrive - University of Southampton\CS\sign language cam\CRAZY CAMERA\hand_landmarker.task"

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

def print_result(result: hand_result, output_image: mp.Image, timestamp_ms: int):
    print('hand landmarker result: {}'.format(result))

options = options(base_options = base_options(model_asset_path=model_path),
                                       num_hands=2,
                                       running_mode=running_mode.LIVE_STREAM,
                                       result_callback=hand_result)

#commenting 

def image(frame):
    return mp.Image(image_format = mp.ImageFormat.SRGB, data=frame)

def draw_model(image,hand_result):
    print(hand_result)
    landmarks_list = hand_result.hand_landmark
    side_list = hand_result.handedness
    result_image = np.copy(image)

    for points in range(len(landmarks_list)):
        landmarks = landmarks_list[points]
        side = side_list[points]

        hand_drawn.draw_landmark(result_image,
                                 landmarks_list,
                                 connections.HAND_CONNECTIONS,
                                 drawing_styles.get_default_hand_landmarks_style(),
                                 drawing_styles.get_default_hand_connections_style())
    height,width, _= result_image.shape
    x_coords = [landmark.x for landmark in landmarks_list]
    y_coords = [landmark.y for landmark in landmarks_list]
    text_x = int(min(x_coords) * width)
    text_y = int(min(y_coords) * height)

    cv.putText(result_image, f"{side_list[0].category_name}",
                (text_x, text_y), cv.FONT_HERSHEY_DUPLEX,
                size, colour, thickness, cv.LINE_AA)
    
    return result_image


# open cam
cam = cv.VideoCapture(0)

# default frame width and height
frame_width = int(cam.get(cv.CAP_PROP_FRAME_WIDTH))
frame_height = int(cam.get(cv.CAP_PROP_FRAME_HEIGHT))

frame_num = 0

fourcc = cv.VideoWriter_fourcc(*'XVID')
out = cv.VideoWriter('output.avi', fourcc, 20.0, (frame_width,frame_height))

with hand_marker.create_from_options(options) as landmarker and open('landmarks.csv', mode = 'w', newline = '') :
    
    while True:
        ret, frame = cam.read()

        if ret == False:
            print('failure to read')
            break
              
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)

        result_image = draw_model(mp_image,hand_result)

        landmarker.detect_async(mp_image,time)

        cv.imshow("HandCam",result_image)
        frame_num+=1
        if cv.waitKey(1) == ord('q'):
            break
               
cam.release()
cv.destroyAllWindows()


