import xgboost as xgb
from xgboost import plot_importance
from matplotlib import pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import pandas as pd
import numpy as np
import warnings
from sklearn import metrics
from sklearn.neural_network import MLPRegressor, MLPClassifier
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from xgboost import XGBRegressor, XGBClassifier 
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from scipy.cluster.vq import whiten
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import Ridge

scaler = MinMaxScaler()

# feature_file = pd.read_excel("临床数据总表.xlsx")
feature_file = pd.read_excel("3.2011-2019-PROM-20250401.xlsx")

x = []# 特征数据
y = []# 标签
data = []

for index, row in feature_file.iterrows():
    for name in feature_file.columns:
        data.append(row[name])
data = np.array(data)
data = data.reshape(-1, len(feature_file.columns))
name = data[:, 0]

data = data.astype(np.float32)
# np.random.shuffle(data)
# np.random.seed(42)

x1 = data[:, 2:15].astype(np.float32)
x2 = data[:, 15:].astype(np.float32)

x = np.concatenate((x1, x2), axis=1)
y = data[:, 1].astype(np.float32)

bool_arr = np.isnan(x)
rows_with_nan = np.any(bool_arr, axis=1)
x[rows_with_nan, :] = 0
has_nan = np.isnan(x).any()
print(f'x has_nan:{has_nan}')  # 输出: True，因为数组中存在NaN
has_nan = np.isnan(y).any()
print(f'y has_nan:{has_nan}')  # 输出: True，因为数组中存在NaN
relative_errors = []
results_1, results_2, results_3 = [], [], []
x = scaler.fit_transform(x)
x = x * 2 - 1

for i in range(10):

    data_num = np.array(x).shape[0]
    start = int(data_num * 0.1 * i)
    end = int(data_num * 0.1 * (i + 1))
    # print('x, y, name shape', np.array(x).shape, np.array(y).shape, name.shape)
    # 生成回归数据集
    x_train_1 = x[:start, :].copy()
    x_train_2 = x[end:, :].copy()
    y_train_1 = y[:start].copy()
    y_train_2 = y[end:].copy()
    name_train_1 = name[:start].copy()
    name_train_2 = name[end:].copy()
    if x_train_1.shape[0] == 0:
        x_train = x_train_2
        y_train = y_train_2
        name_train = name_train_2
    elif x_train_1.shape[0] == 0:
        x_train = x_train_1
        y_train = y_train_1
        name_train = name_train_1
    else:
        x_train = np.concatenate((x_train_1, x_train_2), axis=0)
        y_train = np.concatenate((y_train_1, y_train_2), axis=0)
        name_train = np.concatenate((name_train_1, name_train_2), axis=0)

    x_test = x[start:end, :].copy()
    y_test = y[start:end].copy()
    name_test = name[start:end].copy()
    print('训练集和测试集 shape', x_train.shape, y_train.shape, x_test.shape, y_test.shape)

    # 创建MLPRegressor实例并训练，进行预测
    # regr = MLPRegressor(hidden_layer_sizes=(64, 64, 64, 64), activation="relu",
    #              solver='adam', alpha=0.0001,
    #              batch_size='auto', learning_rate="constant",
    #              learning_rate_init=0.001,
    #              max_iter=5000,tol=1e-4).fit(x_train, y_train)
    regr = MLPClassifier().fit(x_train, y_train)
    # y_pred = regr.predict(x_test)
    y_pred_1 = 1 - regr.predict_proba(x_test)[:, 0]

    # xgbc_model=XGBRegressor()
    # xgbc_model.fit(x_train, y_train)
    # y_pred = xgbc_model.predict(x_test)
    xgbc_model=XGBClassifier()
    xgbc_model.fit(x_train, y_train)
    y_pred_2 = xgbc_model.predict(x_test)

    # rf_regressor = RandomForestRegressor(n_estimators=40, random_state=0)
    # rf_regressor.fit(x_train, y_train)
    # y_pred = rf_regressor.predict(x_test)
    rf_regressor = RandomForestClassifier(n_estimators=40, random_state=0)
    rf_regressor.fit(x_train, y_train)
    y_pred_3 = rf_regressor.predict(x_test)

    # 评估模型
    # print(y_test)
    # print(y_pred)
    # relative_error = np.mean(np.abs(y_test - y_pred) / y_test)
    # max_relative_error = np.max(np.abs(y_test - y_pred) / y_test)
    # print('---------------------------------------------------------------------------')
    # print(f'relative_error: {relative_error}')
    # print(f'max_relative_error: {max_relative_error}')
    # relative_errors.append(relative_error)
    # print('---------------------------------------------------------------------------')
    
    error_1 = np.sum(np.abs(y_test - y_pred_1))/y_test.shape[0]
    error_2 = np.sum(np.abs(y_test - y_pred_2))/y_test.shape[0]
    error_3 = np.sum(np.abs(y_test - y_pred_3))/y_test.shape[0]
    print('---------------------------------------------------------------------------')
    print(f'error_1: {error_1}')
    print(f'error_2: {error_2}')
    print(f'error_3: {error_3}')
    print('---------------------------------------------------------------------------')
    relative_errors.append(error_1)

    # print(test_name.shape)
    # print(y_test.shape)
    # print(y_pred.shape)
    # result = np.concatenate((name_test[:,np.newaxis], y_test[:,np.newaxis], y_pred[:,np.newaxis]), axis=1)
    result_1 = np.concatenate((y_test[:,np.newaxis], y_pred_1[:,np.newaxis]), axis=1)
    result_2 = np.concatenate((y_test[:,np.newaxis], y_pred_2[:,np.newaxis]), axis=1)
    result_3 = np.concatenate((y_test[:,np.newaxis], y_pred_3[:,np.newaxis]), axis=1)
    results_1.append(result_1)
    results_2.append(result_2)
    results_3.append(result_3)

print(relative_errors)
print(np.mean(relative_errors))


import xlwt

book = xlwt.Workbook(encoding="utf-8")
sheet1 = book.add_sheet("Sheet 1")
k = 0
for result in results_1:
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            # print(result[i, j])
            # input()
            sheet1.write(k, j, float(result[i, j]))
        k = k + 1
book.save(f"PROM_MLP_prdict_excel.xls")

book = xlwt.Workbook(encoding="utf-8")
sheet1 = book.add_sheet("Sheet 1")
k = 0
for result in results_2:
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            # print(result[i, j])
            # input()
            sheet1.write(k, j, float(result[i, j]))
        k = k + 1
book.save(f"PROM_XGBoost_prdict_excel.xls")

book = xlwt.Workbook(encoding="utf-8")
sheet1 = book.add_sheet("Sheet 1")
k = 0
for result in results_3:
    for i in range(result.shape[0]):
        for j in range(result.shape[1]):
            # print(result[i, j])
            # input()
            sheet1.write(k, j, float(result[i, j]))
        k = k + 1
book.save(f"PROM_Forest_prdict_excel.xls")





