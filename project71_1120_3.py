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

df_benign['Arbitration_ID_1'] = df_benign['Arbitration_ID']
df_benign['Arbitration_ID_2'] = df_benign['Arbitration_ID'].shift(-1)
df_benign['Arbitration_ID_3'] = df_benign['Arbitration_ID'].shift(-2)

df_seq = df_benign[df_benign['Arbitration_ID_3'].notna()].copy()
df_seq['seq3'] = (
    df_seq['Arbitration_ID_1'].astype(str) + '-' +
    df_seq['Arbitration_ID_2'].astype(str) + '-' +
    df_seq['Arbitration_ID_3'].astype(str)
)
normal_seq_set = set(df_seq['seq3'])

df_intrusion = load_dataset('0_Preliminary/0_Training/Pre_train_D_2.csv')
df_intrusion['Arbitration_ID_1'] = df_intrusion['Arbitration_ID']
df_intrusion['Arbitration_ID_2'] = df_intrusion['Arbitration_ID'].shift(-1)
df_intrusion['Arbitration_ID_3'] = df_intrusion['Arbitration_ID'].shift(-2)

df_intrusion['seq3'] = (
    df_intrusion['Arbitration_ID_1'].astype(str) + '-' +
    df_intrusion['Arbitration_ID_2'].astype(str) + '-' +
    df_intrusion['Arbitration_ID_3'].astype(str)
)
df_eval = df_intrusion[df_intrusion['Arbitration_ID_3'].notna()].copy()
attack = ~df_eval['seq3'].isin(normal_seq_set)
df_eval['y_predicted'] = attack.astype(int)

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report

print('Accuracy = ', accuracy_score(df_eval['y'], df_eval['y_predicted']))
print('Precision = ', precision_score(df_eval['y'], df_eval['y_predicted']))
print('Recall = ', recall_score(df_eval['y'], df_eval['y_predicted']))
print('f1_score = ', f1_score(df_eval['y'], df_eval['y_predicted']))

print(confusion_matrix(df_eval['y'], df_eval['y_predicted']))
print(classification_report(df_eval['y'], df_eval['y_predicted'], digits=4))