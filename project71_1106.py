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

df_benign = load_dataset('0_Preliminary/0_Training/Pre_train_D_1.csv')

df_benign['Arbitration_ID_1'] = df_benign['Arbitration_ID']
a = df_benign['Arbitration_ID_1']
shifted_df1 = df_benign.shift(-1)
shifted_df1['Arbitration_ID_2'] =shifted_df1['Arbitration_ID']
b = shifted_df1['Arbitration_ID_2']
shifted_df2 = df_benign.shift(-2)
shifted_df2['Arbitration_ID_3'] =shifted_df2['Arbitration_ID']
c = shifted_df2['Arbitration_ID_3']

print(pd.concat([df_benign['Timestamp'], a, b, c], axis = 1))

'''
def hex_to_binary(data_str):
    hex_values = data_str.split()
    binary_str = ''.join([f"{int(byte, 16):08b}" for byte in hex_values])
    return binary_str

df_benign['Binary_Data'] = df_benign['Data'].apply(hex_to_binary)

binary_data_split = df_benign['Binary_Data'].apply(lambda x : pd.Series(list(x)))

for i in range(binary_data_split.shape[1]):
    df_benign[f'bit_{i}'] = binary_data_split[i].fillna(0).astype(int)

grouped = df_benign.groupby('Arbitration_ID').apply(lambda x: x.iloc[:, -binary_data_split.shape[1]:].diff().abs().mean())

hamming_df = grouped.reset_index().melt(id_vars = 'Arbitration_ID', var_name = 'Bit Index', value_name = 'Hamming Distance')
hamming_df['Bit Index'] = hamming_df['Bit Index'].str.extract('(\d+)').astype(int)

pivot_table = hamming_df.pivot(index='Arbitration_ID', columns = 'Bit Index', values='Hamming Distance')

plt.figure(figsize=(14,8))
sns.heatmap(pivot_table, cmap="Greens", cbar_kws={'label': 'Hamming distance d'}, vmax = 1)
plt.title("Hamming Distance by Bit Index and Arbitration ID")
plt.xlabel("Bit Index of Payload")
plt.ylabel("Arbitration ID")
plt.show()'''