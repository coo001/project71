import pandas as pd

def load_dataset(path):
    df = pd.read_csv(path)

    assert df.isna().any().any() == False, 'There is at least one missing value.'
    assert df['Timestamp'].is_monotonic_increasing, 'Timestamp is not sorted.'

    df['abstime'] = pd.to_datetime(df['Timestamp'], unit='s').round('us')
    df['monotime'] = df['Timestamp'] - df['Timestamp'].min()
    df['aid_int'] = df['Arbitration_ID'].map(lambda x: int(x,16))
    df['y'] = df['Class'].map({'Normal' : 0, 'Attack': 1})

    return df

df = load_dataset('0_Preliminary/0_Training/Pre_train_D_0.csv')

# print(df['Arbitration_ID'].nunique()) # ID 종류 갯수
# print(df['Arbitration_ID'].unique()) # ID 종류

# print(df.shape[0]) # shpae 수
# print(df['Arbitration_ID'].value_counts()) # 각 ID 당 데이터셋 갯수

# print(df['monotime'].max()) # 데이터셋 시간

# print(df['y'].value_counts())

#n = df.shape[0] / (df['monotime'].max())
#print(f'There are {n:0.02f} CAN messages per second on average')

# df['td'] = df['Timestamp'].diff() # 다음 것과 차이를 저장함
#print(df)

gb = df.groupby('Arbitration_ID') # 그룹 별로 묶어서 무언가를 만들어줌
#print(gb.size())
df['td'] = gb['Timestamp'].diff()
#print(df)

# print(gb['td'].mean())
# gb['TImedelta'].mean().to_dict() # to dict으로 만듦

import matplotlib
import matplotlib.pyplot as plt

gb['td'].mean().plot(kind='bar', figsize=(15,4), logy=True, grid=True)
plt.show()

df_query = df.loc[df['Arbitration_ID'] == '130', 'td']
#print('{} messages obtained'.format(df_query.shape[0]))
df_query.plot.hist()
df_query.plot.density(bw_method=.8)

df_summary = pd.concat([
    gb.size().rename('Count'),
    gb['DLC'].unique(),
    gb['td'].min().rename('Min td'),
    gb['td'].mean().rename('Avg td'),
    gb['td'].max().rename('Max td'),
    gb['td'].std().rename('Std td'),
    gb['Data'].nunique().rename('Num of uniq. payload'),
], axis = 1)

pd.options.display.max_rows = 100
#print(df_summary)
