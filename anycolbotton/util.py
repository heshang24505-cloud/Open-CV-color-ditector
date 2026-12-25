import cv2
import numpy as np


def get_limits(color, is_hsv=False, h_tol=15):
  if not is_hsv:
    c = np.uint8([[color]])
    hsv_color = cv2.cvtColor(c, cv2.COLOR_BGR2HSV)[0][0]
  else:
    hsv_color = color

  h, s, v = int(hsv_color[0]), int(hsv_color[1]), int(hsv_color[2])

  lower_s = max(40, min(80, s - 50))
  lower_v = max(40, min(50, v - 60))

  # Handle red wrap-around near Hue 0 and 179
  if h < h_tol:
    return [
        (
            np.array([0, lower_s, lower_v], dtype=np.uint8),
            np.array([h + h_tol, 255, 255], dtype=np.uint8),
        ),
        (
            np.array([180 - (h_tol - h), lower_s, lower_v], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        ),
    ]
  elif h > 179 - h_tol:
    return [
        (
            np.array([h - h_tol, lower_s, lower_v], dtype=np.uint8),
            np.array([179, 255, 255], dtype=np.uint8),
        ),
        (
            np.array([0, lower_s, lower_v], dtype=np.uint8),
            np.array([(h + h_tol) - 180, 255, 255], dtype=np.uint8),
        ),
    ]
  else:
    return [(
        np.array([h - h_tol, lower_s, lower_v], dtype=np.uint8),
        np.array([h + h_tol, 255, 255], dtype=np.uint8),
    )]
