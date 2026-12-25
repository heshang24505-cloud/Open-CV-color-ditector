import cv2
import numpy as np
from anycol.anycolbotton.util import get_limits

# Define buttons: (Label, BGR Color, Key Shortcut)
COLOR_OPTIONS = [
    ("Blue", (255, 0, 0), ord("1")),
    ("Yellow", (0, 255, 255), ord("2")),
    ("Red", (0, 0, 255), ord("3")),
    ("Green", (0, 200, 0), ord("4")),
    ("Orange", (0, 140, 255), ord("5")),
    ("Clear", (80, 80, 80), ord("c")),
]

active_color = None
active_name = "None"
button_boxes = []  # Stores (x1, y1, x2, y2, name, bgr)


def handle_button_click(event, x, y, flags, param):
  global active_color, active_name
  if event == cv2.EVENT_LBUTTONDOWN:
    for x1, y1, x2, y2, name, bgr in button_boxes:
      if x1 <= x <= x2 and y1 <= y <= y2:
        if name == "Clear":
          active_color = None
          active_name = "None"
        else:
          active_color = list(bgr)
          active_name = name
        break


cap = cv2.VideoCapture(1)
cv2.namedWindow("Frame")
cv2.setMouseCallback("Frame", handle_button_click)

kernel = np.ones((5, 5), np.uint8)

while True:
  ret, frame = cap.read()
  if not ret:
    break

  h_frame, w_frame, _ = frame.shape
  bar_height = 55

  # Track active color ONLY below the button bar (y > bar_height)
  if active_color is not None:
    roi = frame[bar_height:, :]
    hsv_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    ranges = get_limits(active_color, is_hsv=False, h_tol=18)

    mask = np.zeros(hsv_roi.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
      mask = cv2.bitwise_or(mask, cv2.inRange(hsv_roi, lower, upper))

    # Clean noise and fill small holes for accurate rectangles
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    for cnt in contours:
      if cv2.contourArea(cnt) > 800:
        x, y, w, h = cv2.boundingRect(cnt)
        # Offset y by bar_height since we cropped the top bar
        y += bar_height
        cv2.rectangle(frame, (x, y), (x + w, y + h), active_color, 2)
        cv2.putText(
            frame,
            active_name,
            (x, y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            active_color,
            2,
        )

  # Draw top dark toolbar background
  cv2.rectangle(frame, (0, 0), (w_frame, bar_height), (30, 30, 30), -1)

  # Calculate and draw buttons dynamically to fit any webcam width
  button_boxes.clear()
  num_btns = len(COLOR_OPTIONS)
  pad = 8
  btn_w = (w_frame - pad * (num_btns + 1)) // num_btns

  for i, (name, bgr, _) in enumerate(COLOR_OPTIONS):
    x1 = pad + i * (btn_w + pad)
    y1 = 10
    x2 = x1 + btn_w
    y2 = bar_height - 10
    button_boxes.append((x1, y1, x2, y2, name, bgr))

    # Draw button fill
    cv2.rectangle(frame, (x1, y1), (x2, y2), bgr, -1)

    # Highlight the currently active button with a thick white border
    border_thickness = 3 if name == active_name else 1
    cv2.rectangle(
        frame, (x1, y1), (x2, y2), (255, 255, 255), border_thickness
    )

    # Choose black text for bright buttons (Yellow) and white text for dark buttons
    text_color = (0, 0, 0) if name == "Yellow" else (255, 255, 255)
    text_size = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)[0]
    text_x = x1 + (btn_w - text_size[0]) // 2
    text_y = y1 + (y2 - y1 + text_size[1]) // 2
    cv2.putText(
        frame, name, (text_x, text_y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, text_color, 2
    )

  cv2.imshow("Frame", frame)

  key = cv2.waitKey(1) & 0xFF
  if key == ord("q"):
    break
  for name, bgr, shortcut in COLOR_OPTIONS:
    if key == shortcut:
      active_color = None if name == "Clear" else list(bgr)
      active_name = "None" if name == "Clear" else name

cap.release()
cv2.destroyAllWindows()
