# collect.py
import cv2, csv, time
import mediapipe as mp

mp_hands = mp.solutions.hands
labels = ["no click","click","none","Big finger","Pointer finger","Middle finger","Ring finger","Pinky finger"]  # 필요 라벨
current = "none"

cap = cv2.VideoCapture(0)
with mp_hands.Hands(max_num_hands=1, min_detection_confidence=0.5, min_tracking_confidence=0.5) as hands, \
     open("gestures.csv","a", newline="") as f:
    w = csv.writer(f)
    # 헤더는 한 번만
    # w.writerow([f"x{i}" for i in range(63)] + ["label"])
    while True:
        ok, frame = cap.read()
        if not ok: break
        frame = cv2.flip(frame,1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hands.process(rgb)
        if res.multi_hand_landmarks:
            lm = res.multi_hand_landmarks[0].landmark
            vec = []
            for p in lm:
                vec += [p.x, p.y, p.z]
            w.writerow(vec+[current])
            cv2.putText(frame,f"label={current}",(10,30),0,1,(0,255,0),2)
        cv2.imshow("collect", frame)
        k = cv2.waitKey(1) & 0xFF
        if k == 27: break
        if k in [ord(str(i)) for i in range(len(labels))]:
            current = labels[int(chr(k))]
            print("→", current)
cap.release(); cv2.destroyAllWindows()
