import cv2
import numpy as np

def preprocess(image):
    image=image[50:140,:,:]
    image=cv2.cvtColor(image, cv2.COLOR_RGB2YUV)
    image = cv2.resize(image,(200,66))
    return image

def random_flip(image,steering_angle):
    if np.random.rand() < 0.5:
        image = cv2.flip(image,1)
        steering_angle=-steering_angle
    return image, steering_angle


def random_brightness(image):
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    ratio = 1.0 + np.random.uniform(-0.4, 0.4)
    hsv[:,:,2] =  np.clip(hsv[:,:,2] * ratio, 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)
