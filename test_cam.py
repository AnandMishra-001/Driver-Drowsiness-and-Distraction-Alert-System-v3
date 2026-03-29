import cv2

cap = cv2.VideoCapture(0)
print("Opened:", cap.isOpened())
while cap.isOpened():
    ok, frame = cap.read()
    if not ok:
        break
    cv2.imshow("Test Cam", frame)
    if cv2.waitKey(1) & 0xFF == 27:
        break
cap.release()
cv2.destroyAllWindows()