import pandas as pd

example1 = {
    'Fruit' : ['Apple', 'Banana', 'Kiwi', 'Mango'],
    'Color' : ['Green', 'Yellow', 'Green', 'Yellow']
}

df1 = pd.DataFrame(example1)

example2 = [
    {'Fruit' : 'Apple', 'Color': 'Green'},
    {'Fruit' : 'Banana', 'Color' : 'Yellow'},
    {'Fruit' : 'Kiwi', 'Color' : 'Green'},
    {'Fruit' : 'Mango', 'Color' : 'Yellow'},
]

df2 = pd.DataFrame(example2)

#df2.to_csv('./fruit.csv', index=False)



df3 = pd.read_csv('./fruit.csv')
#print(df3)
#print(df3.loc[1:3]) #이건 1-3
#print(df3.iloc[1:3]) #이건 1-2

df = df3.set_index(keys='Fruit')
#print(df.loc['Apple':'Kiwi'])

#열추가
df['Weight'] = ['Light', 'Light', 'Heavy', 'Heavy']
df['Size'] = ['Small', 'Big', 'Small', 'Big']
#길이가 다르면 오류가 납니다

#print(df.loc['Banana':'Mango', 'Color':'Weight'])

#행추가
df.loc['Grape'] = ['Pruple', 'Heavy', 'Big']
df.loc[len(df)] = ['Red', 'Light', 'Small']

df4 = pd.concat([df1, df2], ignore_index = True)
#print(df4)

df4.drop([0], inplace=True)
#print(df4)
'''
print(df['Color']=='Green')
print(df.loc[:,'Color'])
print(df['Color']['Mango'])
print(df['Color'].iloc[3])
'''

filter = df['Color']=='Green'
#print(df[filter])
filter_1 = df['Weight'] == 'Light'
filter_2 = df['Size'] == 'Big'
#print(df[filter_1&filter_2])

df.loc['Banana', 'Color'] = 'Orange'
#print(df)

df['Price'] = [1000,2000,3000,4000,5000,6000]
df['Price'] *= 3
df.loc['Grape'] *= 3
#print(df)

def func(row):
    return row['Color'] + row['Weight']

df5 = df.apply(func, axis='columns')
print(df5)

df5 = df['Color']+df['Weight']
print(df5)