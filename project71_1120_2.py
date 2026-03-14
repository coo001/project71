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

df_stationary = load_dataset('0_Preliminary/0_Training/Pre_train_D_0.csv')

def get_H(series_aid):
    count = series_aid.value_counts()
    p_i = count / series_aid.shape[0]
    return -(p_i*np.log(p_i)).sum()

df_stationary['entropy'] = df_stationary.rolling(window=2402, min_periods=2402, step=10)['aid_int'].apply(get_H)
df_stationary['entropy'] = df_stationary['entropy'].ffill()

df = df_stationary.copy()

entropy_mean = df['entropy'].mean()
entropy_std  = df['entropy'].std()
pd.options.display.max_rows=100
pd.options.display.max_columns=20

threshold_low  = entropy_mean - 3 * entropy_std
threshold_high = entropy_mean + 3 * entropy_std

df_intrusion = load_dataset('0_Preliminary/0_Training/Pre_train_D_2.csv')
df_intrusion['entropy'] = df_intrusion.rolling(window=2402, min_periods=2402, step=10)['aid_int'].apply(get_H)
df_intrusion['entropy'] = df_intrusion['entropy'].ffill()
df_intrusion['threshold_low']  = threshold_low
df_intrusion['threshold_high'] = threshold_high


valid_mask = (
    df_intrusion['entropy'].notna()
)

df_eval = df_intrusion[valid_mask].copy()

attack = (
    ((df_eval['entropy']<df_eval['threshold_low'])|
    (df_eval['entropy']>df_eval['threshold_high']))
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


