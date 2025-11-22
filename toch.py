# jetson_send.py
import cv2
import time
import json
import asyncio
import websockets
import numpy as np

# 미디어파이프 (pip install mediapipe==0.10.* opencv-python==4.*)
import mediapipe as mp
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

WS_URL = "ws://127.0.0.1:8081"  # 아래 server.js가 띄우는 포트
SMOOTH = 0.5                               # 0~1 (클수록 더 부드러움)
CLICK_THRESH = 0.22                        # 검지 굽힘 임계(손 크기 대비)

async def main():
    cap = cv2.VideoCapture(0)  # 필요 시 /dev/videoN 조정
    if not cap.isOpened():
        raise RuntimeError("카메라 열기 실패")

    async with websockets.connect(WS_URL) as ws:
        with mp_hands.Hands(
            max_num_hands=1,
            model_complexity=0,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        ) as hands:
            px, py, prev_click = 0.5, 0.5, False
            last_click_ts = 0.0
            DEBOUNCE = 0.12  # 초

            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                frame = cv2.flip(frame, 1)  # 거울 모드
                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = hands.process(rgb)

                x, y = px, py
                click = False

                if res.multi_hand_landmarks:
                    lm = res.multi_hand_landmarks[0].landmark
                    # 검지 팁(8), PIP(6), 손바닥 기준으로 손 크기(손목0-중지MCP9) 사용
                    ix, iy = lm[8].x, lm[8].y
                    pipx, pipy = lm[6].x, lm[6].y
                    wrist = np.array([lm[0].x, lm[0].y])
                    mid_mcp = np.array([lm[9].x, lm[9].y])

                    finger_len = np.linalg.norm(np.array([ix, iy]) - np.array([pipx, pipy]))
                    hand_size = np.linalg.norm(wrist - mid_mcp) + 1e-6
                    curl_ratio = finger_len / hand_size

                    # 커서 스무딩
                    x = SMOOTH * px + (1 - SMOOTH) * ix
                    y = SMOOTH * py + (1 - SMOOTH) * iy

                    # 클릭(구부림) 판정 + 디바운스
                    now = time.time()
                    if curl_ratio < CLICK_THRESH and (now - last_click_ts) > DEBOUNCE:
                        click = True
                        last_click_ts = now

                    # 시각화(디버그)
                    cx, cy = int(x * w), int(y * h)
                    cv2.circle(frame, (cx, cy), 8, (0, 255, 0), -1)
                    cv2.putText(frame, f"curl={curl_ratio:.2f} click={click}",
                                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2)

                    mp_drawing.draw_landmarks(frame, res.multi_hand_landmarks[0], mp_hands.HAND_CONNECTIONS)

                # 좌표/클릭 전송 (0~1 정규화, 브라우저에서 화면 해상도로 맵핑)
                payload = {
                    "x": float(x),
                    "y": float(y),
                    "click": bool(click),
                    "ts": int(time.time() * 1000)
                }
                try:
                    await ws.send(json.dumps(payload))
                except Exception:
                    # 연결 끊기면 재시도
                    try:
                        # 재연결
                        await asyncio.sleep(0.5)
                        return
                    except:
                        pass

                cv2.imshow("hand debug", frame)
                if cv2.waitKey(1) & 0xFF == 27:
                    break

                px, py, prev_click = x, y, click

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # asyncio.run 이 안 되는 구형 환경이면 아래 두 줄로 대체:
    # loop = asyncio.get_event_loop(); loop.run_until_complete(main())
    asyncio.run(main())
