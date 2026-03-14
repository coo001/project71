import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

def load_dataset(path):
    df = pd.read_csv(path)

    assert df.isna().any().any() == False, 'There is at least one missing value.'
    assert df['Timestamp'].is_monotonic_increasing, 'Timestamp is not sorted.'

    df['abstime'] = pd.to_datetime(df['Timestamp'], unit='s').round('us')
    df['monotime'] = df['Timestamp'] - df['Timestamp'].min()
    df['aid_int'] = df['Arbitration_ID'].map(lambda x: int(x,16))
    df['y'] = df['Class'].map({'Normal' : 0, 'Attack': 1})
    df['Timedelta'] = df.groupby('Arbitration_ID')['Timestamp'].diff()

    return df

df_benign = load_dataset('0_Preliminary/0_Training/Pre_train_D_0.csv')

df_benign[df_benign['Arbitration_ID']=='260'].plot(x='monotime', y=['Timedelta'])
df_td = pd.concat([
    df_benign.groupby('Arbitration_ID')['Timedelta'].mean().rename('mean_driving'),
    df_benign.groupby('Arbitration_ID')['Timedelta'].std().rename('std_driving'),
], axis = 1)
pd.options.display.max_rows=100
pd.options.display.max_columns=20
df_td['threshold_low'] = df_td['mean_driving']-3*df_td['std_driving']
df_td['threshold_high'] = df_td['mean_driving']+3*df_td['std_driving']
df_td_threshold = df_td[['threshold_low', 'threshold_high']]
df_intrusion = load_dataset('0_Preliminary/0_Training/Pre_train_D_2.csv')
df_intrusion = df_intrusion.join(df_td_threshold, on='Arbitration_ID')


valid_mask = (
    df_intrusion['Timedelta'].notna()
)

df_eval = df_intrusion[valid_mask].copy()

attack = (
    ~df_eval['threshold_high'].notna()|
    ~df_eval['threshold_low'].notna()|
    ((df_eval['Timedelta']<df_eval['threshold_low'])|
    (df_eval['Timedelta']>df_eval['threshold_high']))
)
df_eval['y_predicted'] = attack.astype(int)
print(df_eval)
# TN, FP, FN, TP 계산
# Confusion Matrix 계산 (ppt 기준)

y_true = df_eval['y']              # 0=정상, 1=공격
y_pred = df_eval['y_predicted']    # 0=정상, 1=공격

TN = ((y_true == 0) & (y_pred == 0)).sum()
FP = ((y_true == 0) & (y_pred == 1)).sum()
FN = ((y_true == 1) & (y_pred == 0)).sum()
TP = ((y_true == 1) & (y_pred == 1)).sum()
accuracy  = (TP + TN) / (TP + TN + FP + FN)
precision = TP / (TP + FP) if (TP + FP) != 0 else 0
recall    = TP / (TP + FN) if (TP + FN) != 0 else 0
f1_score  = 2 * precision * recall / (precision + recall) if (precision + recall) != 0 else 0

print("TN:", TN)
print("FP:", FP)
print("FN:", FN)
print("TP:", TP)
print(f"Accuracy : {accuracy:.10f}")
print(f"Precision: {precision:.10f}")
print(f"Recall   : {recall:.10f}")
print(f"F1-score : {f1_score:.10f}")
