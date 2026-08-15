import cv2

def run_people_detection():
    v = cv2.VideoCapture("street_traffic_signal.mp4")

    ret1, f1 = v.read()
    ret2, f2 = v.read()

    while v.isOpened() and ret1 and ret2:

        diff = cv2.absdiff(f1, f2)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=3)

        contours, hierarchy = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        display = f1.copy()
        motion_count = 0

        for c in contours:
            if cv2.contourArea(c) < 600:
                continue
            motion_count += 1

            # ---- CONTOUR outline (thin yellow line) ----
            cv2.drawContours(display, [c], -1, (0, 255, 255), 1)

            x, y, w, h = cv2.boundingRect(c)
            cv2.putText(display, f"Person {motion_count}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # ---- info bar ----
        cv2.rectangle(display, (0, 0), (display.shape[1], 40), (20, 20, 20), -1)
        cv2.putText(display, "Video 1: People Motion Detection (Contours)",
                    (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"People Moving: {motion_count}",
                    (display.shape[1] - 220, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Motion Detection", display)

        f1 = f2
        ret2, f2 = v.read()

        # slow motion playback
        if cv2.waitKey(300) & 0xFF == ord("q"):
            break

    v.release()

def run_car_detection():
    v = cv2.VideoCapture(r"C:\Users\Umme Amreen Saba\OneDrive\Desktop\Image_motion_detection\cars.mp4")

    ret1, f1 = v.read()
    ret2, f2 = v.read()

    while v.isOpened() and ret1 and ret2:

        diff = cv2.absdiff(f1, f2)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, thresh = cv2.threshold(blur, 20, 255, cv2.THRESH_BINARY)
        dilated = cv2.dilate(thresh, None, iterations=3)

        contours, hierarchy = cv2.findContours(
            dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        display = f1.copy()
        car_count = 0

        for c in contours:
            if cv2.contourArea(c) < 800:      # cars are bigger, higher threshold
                continue
            car_count += 1

            # ---- RECTANGLE box (green) ----
            x, y, w, h = cv2.boundingRect(c)
            cv2.rectangle(display, (x, y), (x + w, y + h), (0, 255, 0), 2)
            cv2.putText(display, f"Car {car_count}", (x, y - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)

        # ---- info bar ----
        cv2.rectangle(display, (0, 0), (display.shape[1], 40), (20, 20, 20), -1)
        cv2.putText(display, "Video 2: Car Motion Detection (Rectangle Box)",
                    (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        cv2.putText(display, f"Cars Moving: {car_count}",
                    (display.shape[1] - 200, 27),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2)

        cv2.imshow("Motion Detection", display)

        f1 = f2
        ret2, f2 = v.read()

        # slow motion playback
        if cv2.waitKey(200) & 0xFF == ord("q"):
            break

    v.release()


run_people_detection()
run_car_detection()

cv2.destroyAllWindows()