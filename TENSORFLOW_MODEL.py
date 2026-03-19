import CRAZY_CAMERA.py
import sys
import numpy as np
import pandas as pd
import tensorflow as tf
import pyautogui
import time


from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from keras.utils import to_categorical

from PyQt5.QtWidgets import *
from PyQt5.QtCore import QTimer, QDateTime

dataset = pd.read_csv()