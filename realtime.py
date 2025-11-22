# realtime.py
import cv2, time, joblib, numpy as np
from collections import deque

# ===== 사용자 설정 =====
MODEL_PATH = "gesture_svm.joblib"
CAM_INDEX = 0                 # 웹캠 인덱스
SMOOTH_N = 5                  # 최근 N프레임 다수결
DRAW_LANDMARKS = True         # 랜드마크 표시 여부
CLICK_LABEL = "click"         # 클릭 라벨 이름
CLICK_DEBOUNCE = 0.15         # 초 (OS 클릭 디바운스)
# =======================

# (선택) OS 마우스 클릭
try:
    from pynput.mouse import Controller, Button
    mouse = Controller()
except Exception:
    mouse = None

# MediaPipe
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils
mp_style = mp.solutions.drawing_styles


def draw_text(img, text, org, color=(50, 255, 50), scale=0.8, thickness=2):
    """그림자 효과 포함된 텍스트 표시"""
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, (0, 0, 0), thickness+2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def main():
    global DRAW_LANDMARKS  # 함수 안에서 토글 가능하게 전역 선언

    # --- 모델 로드 ---
    model = joblib.load(MODEL_PATH)
    print(f"[INFO] Loaded model: {MODEL_PATH}")

    prob_mode = hasattr(model, "predict_proba")
    classes = getattr(model, "classes_", None)

    # --- 캠 열기 ---
    cap = cv2.VideoCapture(CAM_INDEX)
    if not cap.isOpened():
        raise RuntimeError("웹캠 열기 실패")

    hist = deque(maxlen=SMOOTH_N)
    prev_label = None
    last_click_ts = 0.0
    enable_os_click = False   # 'c'로 토글

    with mp_hands.Hands(
        max_num_hands=1,
        model_complexity=0,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    ) as hands:

        t0 = time.time()
        frames = 0

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = hands.process(rgb)

            # 기본값
            label_raw = "none"
            prob_str = "-"
            ix, iy = 0.5, 0.5

            if res.multi_hand_landmarks:
                lm_obj = res.multi_hand_landmarks[0]
                lm = getattr(lm_obj, "landmarks", None)
                if lm is None:
                    lm = lm_obj.landmark

                vec = []
                for p in lm:
                    vec += [p.x, p.y, p.z]

                if prob_mode:
                    try:
                        proba = model.predict_proba([vec])[0]
                        idx = int(np.argmax(proba))
                        if classes is not None and len(classes) > idx:
                            label_raw = classes[idx]
                        else:
                            label_raw = str(idx)
                        prob_str = f"{proba[idx]:.2f}"
                    except Exception:
                        label_raw = model.predict([vec])[0]
                        prob_str = "-"
                else:
                    label_raw = model.predict([vec])[0]

                ix, iy = lm[8].x, lm[8].y

                if DRAW_LANDMARKS:
                    mp_draw.draw_landmarks(
                        frame, res.multi_hand_landmarks[0],
                        mp_hands.HAND_CONNECTIONS,
                        mp_style.get_default_hand_landmarks_style(),
                        mp_style.get_default_hand_connections_style()
                    )

            # 스무딩
            hist.append(str(label_raw))
            smooth_label = max(set(hist), key=hist.count)

            # 커서 점
            cx, cy = int(ix * w), int(iy * h)
            cv2.circle(frame, (cx, cy), 10, (0, 255, 0), -1)

            # FPS
            frames += 1
            dt = time.time() - t0
            fps = frames / dt if dt > 0 else 0.0

            # HUD
            draw_text(frame, f"Label: {smooth_label} (raw:{label_raw})  Prob:{prob_str}", (10, 30))
            draw_text(frame, f"FPS: {fps:.1f}   ClickOS:{int(enable_os_click)}", (10, 60))

            # OS 클릭
            if enable_os_click and mouse is not None:
                now = time.time()
                if prev_label != smooth_label and smooth_label == CLICK_LABEL:
                    if now - last_click_ts > CLICK_DEBOUNCE:
                        try:
                            # mouse.position = (cx, cy)  # 실제 커서 이동 (필요시 주석 해제)
                            mouse.click(Button.left, 1)
                            last_click_ts = now
                        except Exception as e:
                            draw_text(frame, f"OS click error: {e}",
                                      (10, 90), color=(0, 200, 255))

            prev_label = smooth_label

            cv2.imshow("Realtime Gesture Test", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == 27:                 # ESC: 종료
                break
            elif k == ord('c'):         # 'c': OS 클릭 토글
                enable_os_click = not enable_os_click
            elif k == ord('l'):         # 'l': 랜드마크 표시 토글
                DRAW_LANDMARKS = not DRAW_LANDMARKS

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
