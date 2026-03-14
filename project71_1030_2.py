import pandas as pd
import matplotlib.pyplot as plt

def load_dataset(path):
    df = pd.read_csv(path)

    assert df.isna().any().any() == False, 'There is at least one missing value.'
    assert df['Timestamp'].is_monotonic_increasing, 'Timestamp is not sorted.'

    df['abstime'] = pd.to_datetime(df['Timestamp'], unit='s').round('us')
    df['monotime'] = df['Timestamp'] - df['Timestamp'].min()
    df['aid_int'] = df['Arbitration_ID'].map(lambda x: int(x,16))
    df['y'] = df['Class'].map({'Normal' : 0, 'Attack': 1})

    return df

df_stationary = load_dataset('0_Preliminary/0_Training/Pre_train_S_0.csv')
df_driving = load_dataset('0_Preliminary/0_Training/Pre_train_D_0.csv')

import numpy as np

def get_H(series_aid):
    count = series_aid.value_counts()
    p_i = count/series_aid.shape[0]
    return - (p_i*np.log(p_i)).sum()*2

#print(get_H(df_stationary['Arbitration_ID']), get_H(df_driving['Arbitration_ID']))

#df_driving['entropy'] = df_driving.rolling(window=2402, min_periods=2402, step=10)['aid_int'].apply(get_H)
#df_driving['entropy'] = df_driving['entropy'].ffill()
#df_driving.plot(x='monotime', y='entropy', figsize=(12,3))
#plt.show()

df_intrusion = load_dataset('0_Preliminary/0_Training/Pre_train_D_1.csv')
df_intrusion['entropy'] = df_intrusion.rolling(window=2402, min_periods=2402, step=10)['DLC'].apply(get_H)
df_intrusion['entropy'] = df_intrusion['entropy'].ffill()
df_intrusion.plot(x='monotime', y=['entropy','y'])

plt.show()