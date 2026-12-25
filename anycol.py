import cv2
import numpy as np

selected_hsv = None
selected_bgr = None

def pick_color(event, x, y, flags, param):
    global selected_hsv, selected_bgr
    if event == cv2.EVENT_LBUTTONDOWN:
        frame = param["frame"]
        hsv = param["hsv"]

        # Sample a 5x5 patch around the click to avoid single-pixel camera noise
        y1, y2 = max(0, y - 2), min(frame.shape[0], y + 3)
        x1, x2 = max(0, x - 2), min(frame.shape[1], x + 3)

        selected_bgr = np.mean(frame[y1:y2, x1:x2], axis=(0, 1)).astype(int)
        selected_hsv = np.mean(hsv[y1:y2, x1:x2], axis=(0, 1)).astype(int)

def get_dynamic_mask(hsv_img, target_hsv, h_tol=15, s_tol=70, v_tol=70):
    h, s, v = int(target_hsv[0]), int(target_hsv[1]), int(target_hsv[2])

    s_min, s_max = max(40, s - s_tol), min(255, s + s_tol)
    v_min, v_max = max(40, v - v_tol), min(255, v + v_tol)

    # Handle Red hue wrap-around near 0 and 179
    if h - h_tol < 0:
        mask1 = cv2.inRange(hsv_img, np.array([0, s_min, v_min]), np.array([h + h_tol, s_max, v_max]))
        mask2 = cv2.inRange(hsv_img, np.array([180 + (h - h_tol), s_min, v_min]), np.array([179, s_max, v_max]))
        return cv2.bitwise_or(mask1, mask2)
    elif h + h_tol > 179:
        mask1 = cv2.inRange(hsv_img, np.array([h - h_tol, s_min, v_min]), np.array([179, s_max, v_max]))
        mask2 = cv2.inRange(hsv_img, np.array([0, s_min, v_min]), np.array([(h + h_tol) - 180, s_max, v_max]))
        return cv2.bitwise_or(mask1, mask2)
    else:
        lower = np.array([h - h_tol, s_min, v_min], dtype=np.uint8)
        upper = np.array([h + h_tol, s_max, v_max], dtype=np.uint8)
        return cv2.inRange(hsv_img, lower, upper)

cap = cv2.VideoCapture(1)
cv2.namedWindow("Frame")
kernel = np.ones((5, 5), np.uint8)
frame_data = {}

cv2.setMouseCallback("Frame", pick_color, frame_data)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    hsvImage = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    frame_data["frame"] = frame
    frame_data["hsv"] = hsvImage

    if selected_hsv is not None:
        mask = get_dynamic_mask(hsvImage, selected_hsv)

        # Clean up noise and fill holes for a tight bounding box
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        for cnt in contours:
            if cv2.contourArea(cnt) > 800:
                x, y, w, h = cv2.boundingRect(cnt)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)

        # Draw a small swatch in the top-left showing the selected color
        swatch_color = tuple(int(c) for c in selected_bgr)
        cv2.rectangle(frame, (10, 10), (50, 50), swatch_color, -1)
        cv2.rectangle(frame, (10, 10), (50, 50), (255, 255, 255), 2)
    else:
        cv2.putText(frame, "Click any object to track its color", (15, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    cv2.imshow("Frame", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
    elif key == ord('c'):
        selected_hsv = None

cap.release()
cv2.destroyAllWindows()
