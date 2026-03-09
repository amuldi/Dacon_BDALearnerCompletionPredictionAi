import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
import os

warnings.filterwarnings('ignore')

print("V8: Binary F1 비율 기반 전략 시작")

# ====================================================
# [1] 데이터 로드
# ====================================================
train = pd.read_csv('data/train.csv')
test = pd.read_csv('data/test.csv')
submission = pd.read_csv('data/sample_submission.csv')

# ====================================================
# [2] 기본 전처리
# ====================================================
train['null_count'] = train.isnull().sum(axis=1)
test['null_count'] = test.isnull().sum(axis=1)

drop_cols = ['ID', 'class3', 'class4', 'contest_award', 
             'contest_participation', 'idea_contest']

train = train.drop(columns=drop_cols)
test = test.drop(columns=drop_cols)

# ====================================================
# [3] 텍스트 통합 + TF-IDF
# ====================================================
text_cols = ['whyBDA', 'what_to_gain', 'hope_for_group']

for col in text_cols:
    train[col] = train[col].fillna('')
    test[col] = test[col].fillna('')

train['all_text'] = train[text_cols].agg(' '.join, axis=1)
test['all_text'] = test[text_cols].agg(' '.join, axis=1)

tfidf = TfidfVectorizer(
    max_features=200,
    ngram_range=(1,2),
    min_df=3,
    max_df=0.9
)

full_text = pd.concat([train['all_text'], test['all_text']])
tfidf.fit(full_text)

train_tfidf = tfidf.transform(train['all_text']).toarray()
test_tfidf = tfidf.transform(test['all_text']).toarray()

tfidf_cols = [f'tfidf_{i}' for i in range(train_tfidf.shape[1])]

train_tfidf_df = pd.DataFrame(train_tfidf, columns=tfidf_cols)
test_tfidf_df = pd.DataFrame(test_tfidf, columns=tfidf_cols)

train = pd.concat([train.reset_index(drop=True), train_tfidf_df], axis=1)
test = pd.concat([test.reset_index(drop=True), test_tfidf_df], axis=1)

train = train.drop(columns=text_cols + ['all_text', 'incumbents_lecture_scale_reason'])
test = test.drop(columns=text_cols + ['all_text', 'incumbents_lecture_scale_reason'])

# ====================================================
# [4] 라벨 인코딩
# ====================================================
cat_cols = train.select_dtypes(include=['object']).columns

for col in cat_cols:
    train[col] = train[col].fillna('None').astype(str)
    test[col] = test[col].fillna('None').astype(str)
    
    le = LabelEncoder()
    full_data = pd.concat([train[col], test[col]])
    le.fit(full_data)
    
    train[col] = le.transform(train[col])
    test[col] = le.transform(test[col])

train = train.fillna(-1)
test = test.fillna(-1)

X = train.drop(columns=['completed'])
y = train['completed']

print("최종 피처 개수:", X.shape[1])
print("Train Positive 비율:", y.mean())

# ====================================================
# [5] 클래스 불균형 계산
# ====================================================
pos_ratio = y.mean()
scale_pos_weight = (1 - pos_ratio) / pos_ratio

# ====================================================
# [6] 모델 학습
# ====================================================
n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

oof_preds = np.zeros(len(X))
final_test_preds = np.zeros(len(test))

for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
    
    X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
    
    model_lgb = lgb.LGBMClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        num_leaves=64,
        subsample=0.8,
        colsample_bytree=0.8,
        class_weight='balanced',
        random_state=42,
        n_jobs=-1
    )
    
    model_lgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        eval_metric='binary_logloss',
        callbacks=[lgb.early_stopping(150)]
    )
    
    model_xgb = xgb.XGBClassifier(
        n_estimators=1500,
        learning_rate=0.03,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        random_state=42,
        n_jobs=-1,
        eval_metric='logloss'
    )
    
    model_xgb.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],
        verbose=False
    )
    
    p_lgb = model_lgb.predict_proba(X_val)[:, 1]
    p_xgb = model_xgb.predict_proba(X_val)[:, 1]
    
    oof_preds[val_idx] = 0.6*p_lgb + 0.4*p_xgb
    
    final_test_preds += (
        0.6*model_lgb.predict_proba(test)[:,1] +
        0.4*model_xgb.predict_proba(test)[:,1]
    ) / n_splits
    
    print(f"Fold {fold+1} 완료")

# ====================================================
# [7] OOF 기반 최적 비율 탐색 전략
# ====================================================

best_ratio = 0
best_score = 0

for ratio in np.arange(0.1, 0.6, 0.01):
    n_pos = int(len(oof_preds) * ratio)
    idx = np.argsort(-oof_preds)
    preds = np.zeros(len(oof_preds))
    preds[idx[:n_pos]] = 1
    score = f1_score(y, preds)
    
    if score > best_score:
        best_score = score
        best_ratio = ratio

print("OOF 기준 최적 비율:", best_ratio)
print("OOF F1:", best_score)

# test 데이터에 동일 비율 적용
sorted_idx = np.argsort(-final_test_preds)
n_test_pos = int(len(test) * best_ratio)

final_preds = np.zeros(len(test))
final_preds[sorted_idx[:n_test_pos]] = 1

submission['completed'] = final_preds

# ====================================================
# [8] 저장
# ====================================================
if not os.path.exists('output'):
    os.makedirs('output')

save_path = 'output/final_ratio_strategy_v8.csv'
submission.to_csv(save_path, index=False)

print("저장 완료:", save_path)
print(np.percentile(oof_preds, [10,20,30,40,50,60,70,80,90]))