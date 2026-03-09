# 🎓데이콘 x BDA 제 2회 학습자 수료 예측 AI 경진대회

---

## 📌 프로젝트 소개

온라인 교육 특성상 발생하는 **중도 이탈 문제**를 해결하기 위해 개발된 프로젝트입니다.

BDA(Big Data Analysis)는 전국 70개 이상 대학 네트워크를 보유한 빅데이터 학회로, 학회원 6,000명 이상의 수료 데이터를 보유하고 있습니다. 학습자의 사전 설문 정보만으로 수료 가능성을 예측함으로써, **이탈 위험 학습자를 조기에 식별**하고 맞춤형 관리를 가능하게 합니다.

- **대회**: 데이콘 x BDA 제 2회 학습자 수료 예측 AI 경진대회
- **평가 지표**: F1 Score (Binary Classification)
- **데이터**: BDA 9기 학습자 설문 데이터 → 10기 수료 여부 예측

---

## ✨ 주요 기능

- **TF-IDF 텍스트 피처 추출**: 지원 동기(`whyBDA`), 목표(`what_to_gain`), 팀 활동 희망사항(`hope_for_group`) 등 자유 응답 텍스트를 벡터화하여 의미론적 특징 반영
- **Null Count 피처**: 설문 미응답 수를 성실성 지표로 활용
- **파생 피처 생성**: 텍스트 길이, 다중 선택 항목 개수 등 응답 패턴 수치화
- **3-Model 앙상블**: XGBoost + LightGBM + CatBoost 균등 앙상블로 예측 안정성 향상
- **클래스 불균형 처리**: `scale_pos_weight` 및 `class_weight='balanced'` 적용
- **OOF 기반 최적 Threshold 탐색**: Threshold 및 Positive 비율 전략 중 선택적 적용

---

## 🛠 기술 스택

| 분류 | 기술 |
|------|------|
| **Language** | Python 3.9+ |
| **ML Models** | XGBoost, LightGBM, CatBoost |
| **Feature Engineering** | scikit-learn (TF-IDF, LabelEncoder, StratifiedKFold) |
| **Data Processing** | Pandas, NumPy |
| **Evaluation** | F1 Score (Binary) |

---

## 🗂 시스템 구조

```
BDA-Completion-Prediction/
│
├── data/
│   ├── train.csv              # BDA 9기 학습자 데이터 (정답 포함)
│   ├── test.csv               # BDA 10기 학습자 데이터 (예측 대상)
│   └── sample_submission.csv  # 제출 양식
│
├── output/
│   ├── final_ensemble_v6_nlp.csv       # V6: 3-model 앙상블 결과
│   └── final_ratio_strategy_v8.csv     # V8: 비율 기반 전략 결과
│
├── main.py     # V6: XGBoost + LightGBM + CatBoost 앙상블 (TF-IDF per column)
├── test.py     # V8: XGBoost + LightGBM (통합 TF-IDF + 비율 전략)
└── README.md
```

### 모델 파이프라인

```
Raw CSV
  │
  ▼
[전처리]  Null Count / Drop Columns
  │
  ▼
[피처]    TF-IDF Vectorization + 파생 변수 생성
  │
  ▼
[인코딩]  Label Encoding (Categorical)
  │
  ▼
[학습]    StratifiedKFold + Ensemble (XGB + LGB + CAT)
  │
  ▼
[후처리]  OOF Threshold 최적화 / Positive 비율 전략
  │
  ▼
submission.csv
```

---

## ⚙️ 실행 방법

### 1. Clone

```bash
git clone https://github.com/your-username/bda-completion-prediction.git
cd bda-completion-prediction
```

### 2. Install

```bash
pip install pandas numpy scikit-learn xgboost lightgbm catboost
```

### 3. Run

```bash
# V6: 3-model 앙상블 (XGBoost + LightGBM + CatBoost)
python main.py

# V8: LightGBM + XGBoost + Positive 비율 전략
python test.py
```

> ⚠️ `data/` 디렉토리에 `train.csv`, `test.csv`, `sample_submission.csv`가 있어야 합니다.

---

## 📖 사용 방법

```python
# 예측 결과는 output/ 디렉토리에 저장됩니다.
# V6 결과
output/final_ensemble_v6_nlp.csv

# V8 결과
output/final_ratio_strategy_v8.csv
```

결과 파일 형식:

| ID | completed |
|----|-----------|
| 1  | 1         |
| 2  | 0         |
| 3  | 1         |

---

## 📊 프로젝트 결과 / 성과

### 성능
| 버전 | 전략 | 특징 |
|------|------|------|
| V6 | XGB + LGB + CatBoost 균등 앙상블 | 컬럼별 TF-IDF 20개, 10-Fold |
| V8 | LGB(0.6) + XGB(0.4) 가중 앙상블 | 통합 TF-IDF 200개 (bigram), 비율 기반 후처리 |

### 핵심 인사이트
- 자유 응답 텍스트(지원 동기, 학습 목표)가 수료 예측에 유의미한 피처로 작용
- 설문 응답 수(Null Count)는 학습 성실성을 나타내는 강력한 지표
- OOF 기반 Positive 비율 전략이 단순 Threshold 탐색보다 클래스 불균형 상황에서 안정적인 F1 확보에 유효
- CatBoost 추가 시 앙상블 다양성 증가로 일반화 성능 향상

### 학습 포인트
- 정형 데이터 + 텍스트 데이터 혼합 처리 경험 (TF-IDF 통합)
- 클래스 불균형 데이터에서의 Threshold 최적화 전략 비교
- 다중 모델 앙상블 설계 및 OOF 검증 방법론 적용

---

## 📄 라이선스

This project is licensed under the [MIT License](LICENSE).

---

> 대회 링크: [데이콘 x BDA 제 2회 학습자 수료 예측 AI 경진대회](https://dacon.io/competitions/official/236664/overview/description)
