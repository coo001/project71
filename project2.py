import pandas as pd
df = pd.read_csv('0_Preliminary/0_Training/Pre_train_S_1.csv')
#print(df)

#filter = df['Class'] == 'Attack'
#filter1 = df['SubClass'] == 'Flooding'
#filter2 = df['SubClass'] == 'Fuzzing'
#filter3 = df['SubClass'] == 'Spoofing'
#filter4 = df['SubClass'] == 'Replay'

df2 = df.query('DLC in (4,6)')

condition1 = (df['Data'] == "00 00 00 00 00 00 08 EB")
condition2 = (df['Timestamp']>=50)
df3 = df[condition1 & condition2]

#print(df.isna().any())
#isna -> Returns a Dataframe of booleans
#any -> Returns a series of booleans

import time
'''
start = time.time()
#case 1. manual iteration
for i in range(len(df['Timestamp'])-1):
    if not (df.loc[i+1, 'Timestamp']>df.loc[i, 'Timestamp']):
        print('[Case 1] Something went wrong.')
        break
else:
    print('[Case 1] The dataset is sorted by timestamp.')

end = time.time()
print("[Case 1] Code run time: ", end-start, 's')

start = time.time()
#case 2. Pandas API
is_sorted = df['Timestamp'].is_monotonic_increasing
if is_sorted:
    print('[Case 2] The dataset is sorted by timestamp.')
else:
    print('[Case 2] Something went wrong.')
end = time.time()
print("[Case 2] Code run time: ", end-start, 's')
'''

#print(df.info())
df['abstime'] = pd.to_datetime(df['Timestamp'], unit = 's').round('us')
df['monotime'] = df['Timestamp'] - df['Timestamp'].min()
print(df[['Timestamp', 'abstime', 'monotime']])

def func_hexstr_to_int(value):
    return int(value, 16)

df['aid_int'] = df['Arbitration_ID'].map(func_hexstr_to_int)
#df[['Arbitration_ID', 'aid_int']]

dict_class = {'Normal':0, 'Attack':1}
df['y'] = df['Class'].map(dict_class)
#df[['Class', 'y']].loc[365300:365300+5]

#df.to_csv('./S1.csv', index=False)
#print(df)
