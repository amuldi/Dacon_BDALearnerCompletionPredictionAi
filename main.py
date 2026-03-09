import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer # [New] 텍스트 분석 도구
import warnings
import os

warnings.filterwarnings('ignore')

print(" V6: TF-IDF (텍스트 내용 분석) 가동...")

# ====================================================
# [1] 데이터 로드
# ====================================================
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
submission = pd.read_csv('data/sample_submission.csv')

# ====================================================
# [2] 전처리 & 피처 엔지니어링
# ====================================================
# 2-1. Null Count (성실성 지표 - V4의 핵심 유지)
train['null_count'] = train.isnull().sum(axis=1)
test['null_count'] = test.isnull().sum(axis=1)

drop_cols = ['ID', 'class3', 'class4', 'contest_award', 'contest_participation', 'idea_contest']
train = train.drop(columns=drop_cols)
test = test.drop(columns=drop_cols)

# 2-2. 파생 변수 (길이, 개수)
def create_derived_features(df):
    text_cols = ['whyBDA', 'what_to_gain', 'hope_for_group', 'incumbents_lecture_scale_reason']
    for col in text_cols:
        df[f'{col}_len'] = df[col].fillna('').apply(len)
        
    multi_cols = ['certificate_acquisition', 'desired_certificate', 'desired_job_except_data', 
                  'incumbents_company_level', 'incumbents_lecture', 'onedayclass_topic']
    for col in multi_cols:
        df[f'{col}_count'] = df[col].fillna('').astype(str).apply(lambda x: len(x.split(',')) if x != '' else 0)
    return df

train = create_derived_features(train)
test = create_derived_features(test)

# ====================================================
# 2-3. 텍스트 데이터 벡터화 (TF-IDF)
# ====================================================
print("🔤 텍스트 분석 중 (단어의 의미를 숫자로 변환)...")

# 분석할 텍스트 컬럼들
text_features = ['whyBDA', 'what_to_gain', 'hope_for_group']

# 모든 텍스트를 하나로 합침 (train + test)
for col in text_features:
    # 결측치 채우기
    train[col] = train[col].fillna('없음')
    test[col] = test[col].fillna('없음')
    
    # TF-IDF 설정 (가장 중요한 단어 20개만 뽑음)
    tfidf = TfidfVectorizer(max_features=20, tokenizer=None, analyzer='word')
    
    # 학습
    full_text = pd.concat([train[col], test[col]])
    tfidf.fit(full_text)
    
    # 변환
    train_tfidf = tfidf.transform(train[col]).toarray()
    test_tfidf = tfidf.transform(test[col]).toarray()
    
    # 데이터프레임에 붙이기 (컬럼명: whyBDA_tfidf_0, whyBDA_tfidf_1 ...)
    for i in range(train_tfidf.shape[1]):
        train[f'{col}_tfidf_{i}'] = train_tfidf[:, i]
        test[f'{col}_tfidf_{i}'] = test_tfidf[:, i]

# 기존 텍스트 컬럼은 이제 삭제 
train = train.drop(columns=text_features + ['incumbents_lecture_scale_reason'])
test = test.drop(columns=text_features + ['incumbents_lecture_scale_reason'])

# 2-4. 라벨 인코딩
cat_cols = train.select_dtypes(include=['object']).columns
for col in cat_cols:
    train[col] = train[col].fillna('None').astype(str)
    test[col] = test[col].fillna('None').astype(str)
    
    le = LabelEncoder()
    full_data = pd.concat([train[col], test[col]], axis=0)
    le.fit(full_data)
    train[col] = le.transform(train[col])
    test[col] = le.transform(test[col])

train = train.fillna(-1)
test = test.fillna(-1)

X = train.drop(columns=['completed'])
y = train['completed']

print(f"최종 피처 개수: {X.shape[1]}개 (텍스트 피처 추가됨)")

# ====================================================
# [3] 모델 학습 (3대장 앙상블)
# ====================================================
n_splits = 10
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X))
final_test_preds = np.zeros(len(test))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    # 1. XGBoost
    model_xgb = xgb.XGBClassifier(n_estimators=1000, learning_rate=0.03, max_depth=7,
                                  subsample=0.8, colsample_bytree=0.8, random_state=42,
                                  n_jobs=-1, eval_metric='logloss')
    model_xgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)
    
    # 2. LightGBM
    model_lgb = lgb.LGBMClassifier(n_estimators=1000, learning_rate=0.03, max_depth=7, num_leaves=31,
                                   subsample=0.8, colsample_bytree=0.8, random_state=42,
                                   n_jobs=-1, verbose=-1)
    model_lgb.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
    
    # 3. CatBoost
    model_cat = CatBoostClassifier(n_estimators=1000, learning_rate=0.03, depth=7,
                                   random_state=42, verbose=0, allow_writing_files=False)
    model_cat.fit(X_tr, y_tr, eval_set=[(X_val, y_val)])
    
    # 앙상블 (검증)
    p_xgb = model_xgb.predict_proba(X_val)[:, 1]
    p_lgb = model_lgb.predict_proba(X_val)[:, 1]
    p_cat = model_cat.predict_proba(X_val)[:, 1]
    oof_preds[val_idx] = (p_xgb + p_lgb + p_cat) / 3
    
    # 앙상블 (테스트)
    final_test_preds += ((model_xgb.predict_proba(test)[:, 1] + 
                          model_lgb.predict_proba(test)[:, 1] + 
                          model_cat.predict_proba(test)[:, 1]) / 3) / n_splits
    
    print(f"Fold {fold+1} 완료")

# ====================================================
# [4] Threshold 최적화 & 저장
# ====================================================
best_score = 0
best_thresh = 0
for thr in np.arange(0.2, 0.6, 0.001):
    prediction = (oof_preds >= thr).astype(int)
    score = f1_score(y, prediction)
    if score > best_score:
        best_score = score
        best_thresh = thr

print("="*40)
print(f"🎯 NLP 적용 후 최적 Threshold: {best_thresh:.4f}")
print("="*40)

final_preds = (final_test_preds >= best_thresh).astype(int)
submission['completed'] = final_preds

if not os.path.exists('output'): os.makedirs('output')
save_path = 'output/final_ensemble_v6_nlp.csv'
submission.to_csv(save_path, index=False)

print(f" 저장 완료: {save_path}")