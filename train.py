# train.py
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.svm import SVC
import joblib

CSV_PATH = "gestures.csv"
N_FEATS = 63  # 21 랜드마크 × (x,y,z)

# 1) 헤더가 없다고 가정하고 읽기
df = pd.read_csv(CSV_PATH, header=None)

# 2) 공백/빈 줄 제거
df = df.dropna(how="any")

# 3) 컬럼 개수 확인 & 이름 부여
expected_cols = N_FEATS + 1  # features + label
if df.shape[1] != expected_cols:
    raise ValueError(f"CSV 열 수가 {df.shape[1]}개 입니다. (기대: {expected_cols}) - 수집 파일 확인 필요")

df.columns = [f"x{i}" for i in range(N_FEATS)] + ["label"]

# (선택) 라벨 앞뒤 공백 제거
df["label"] = df["label"].astype(str).str.strip()

# (선택) 허용 라벨만 필터링
ALLOWED = {"no click","click","none","Big finger","Pointer finger","Middle finger","Ring finger","Pinky finger"}
df = df[df["label"].isin(ALLOWED)]

# 데이터/라벨 분리
X = df.drop(columns=["label"]).values
y = df["label"].values

# 파이프라인 학습
pipe = Pipeline([
    ("scaler", StandardScaler()),
    ("clf", SVC(kernel="rbf", C=10, gamma="scale", probability=True))
])

# K-fold 성능
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
f1s = []
for tr, va in skf.split(X, y):
    pipe.fit(X[tr], y[tr])
    pred = pipe.predict(X[va])
    f1s.append(f1_score(y[va], pred, average="macro"))
print("CV F1(macro):", sum(f1s)/len(f1s))

# 홀드아웃 평가 + 저장
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
pipe.fit(Xtr, ytr)
pred = pipe.predict(Xte)
print(confusion_matrix(yte, pred))
print(classification_report(yte, pred, digits=4))

joblib.dump(pipe, "gesture_svm.joblib")
print("saved -> gesture_svm.joblib")
