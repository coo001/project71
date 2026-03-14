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

df_stationary = load_dataset('0_Preliminary/0_Training/Pre_train_S_1.csv')

def get_H(series_aid):
    count = series_aid.value_counts()
    p_i = count / series_aid.shape[0]
    return -(p_i*np.log(p_i)).sum()

df_stationary['entropy'] = df_stationary.rolling(window=2402, min_periods=2402, step=10)['aid_int'].apply(get_H)
df_stationary['entropy'] = df_stationary['entropy'].ffill()

df_stationary_except_nan = df_stationary[(~df_stationary['Timedelta'].isna())&(~df_stationary['entropy'].isna())]
features_stationary = df_stationary_except_nan[['aid_int', 'Timedelta', 'entropy']]
labels_stationary = df_stationary_except_nan['y']

from sklearn.model_selection import train_test_split

data_stationary_train, data_stationary_test, target_stationary_train, target_stationary_test = \
train_test_split(features_stationary, labels_stationary, test_size=0.1, random_state=10)

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

def Training(data_train, target_train):
    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,      
        min_samples_leaf=5, 
        max_features='sqrt', 
        random_state=101
    )
    model.fit(data_train, target_train)
    return model

data_stationary_train = np.array(data_stationary_train)
data_stationary_test = np.array(data_stationary_test)
target_stationary_train = np.array(target_stationary_train)
target_stationary_test = np.array(target_stationary_test)

model_stationary = Training(data_stationary_train, target_stationary_train)

from sklearn.metrics import *

def Evaluation(model, data_test, target_test):
    Prediction = model.predict(data_test)
    print("{}:".format('RandomForest Confusion matrix: \n'), confusion_matrix(target_test, Prediction))
    print("{}:".format('RandomForest Accuracy: \n'), accuracy_score(target_test, Prediction))
    print("{}:".format('RandomForest Precision: \n'), precision_score(target_test, Prediction))
    print("{}:".format('RandomForest Recall: \n'), recall_score(target_test, Prediction))
    print("{}:".format('DecisionTree F1 score: \n'), f1_score(target_test, Prediction))

Evaluation(model_stationary, data_stationary_test, target_stationary_test)