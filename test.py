# test_model.py
import pandas as pd
import joblib
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# -----------------------
# 경로 설정
CSV_PATH = "gestures.csv"
MODEL_PATH = "gesture_svm.joblib"
N_FEATS = 63  # 21 랜드마크 × (x,y,z)
# -----------------------

# 1. 모델 로드
model = joblib.load(MODEL_PATH)
print(f"[INFO] 모델 로드 완료: {MODEL_PATH}")

# 2. CSV 로드 (헤더 자동 감지)
df = pd.read_csv(CSV_PATH, header=None)
if df.shape[1] == N_FEATS + 1:
    df.columns = [f"x{i}" for i in range(N_FEATS)] + ["label"]
elif "label" not in df.columns:
    raise ValueError("CSV에 label 컬럼이 없습니다. 헤더 확인 필요.")

# 3. 데이터 분리
X = df.drop(columns=["label"]).values
y_true = df["label"].astype(str).str.strip().values

# 4. 예측
y_pred = model.predict(X)

# 5. 성능 지표 출력
print("\n[성능 지표]")
print(f"정확도: {accuracy_score(y_true, y_pred):.4f}")
print("\n혼동행렬:")
print(confusion_matrix(y_true, y_pred))
print("\n분류 리포트:")
print(classification_report(y_true, y_pred, digits=4))

# 6. 일부 샘플 예측 결과 확인
print("\n[샘플 예측 결과 10개]")
for i in range(10):
    print(f"{i+1}. 실제: {y_true[i]} → 예측: {y_pred[i]}")
