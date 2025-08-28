#!/usr/bin/env python
# -*- coding: UTF-8 -*-
# @Time    : 2023-07-20 9:59
# @Author  : zx\zd
# @FileName: main
# @Software: PyCharm
import math
import sys

from matplotlib import pyplot as plt
from sklearn.ensemble import VotingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import  roc_curve, auc, f1_score
from sklearn.model_selection import cross_val_score
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import classification_report
from sklearn.naive_bayes import GaussianNB
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
import seaborn as sns
import time

timestamp = time.strftime("%Y%m%d_%H%M%S")
log_file = open(f'output_log_{timestamp}.txt', 'w')


class Logger:
    def __init__(self, file):
        self.terminal = sys.stdout  
        self.log = file

    def write(self, message):
        self.terminal.write(message)  
        self.log.write(message)  

    def flush(self):
        self.terminal.flush()
        self.log.flush()


sys.stdout = Logger(log_file)


def model_select(x_train, y_train, iter_num):
    # 超参数初始化
    lr_c_min = 0.05
    lr_c_max = 0.15
    svm_c_min = 1
    svm_c_max = 5
    svm_gamma_min = 0.001
    svm_gamma_max = 1
    dt_max_depth_min = 10
    dt_max_depth_max =20
    knn_n_neighbors_min = 3
    knn_n_neighbors_max = 10 
    hyperparameters = {}

    hyperparameters["lr"] = {"C": list(np.linspace(lr_c_min, lr_c_max, 10))}
    hyperparameters["svm"] = {"C": list(np.linspace(svm_c_min, svm_c_max, 10)),
                              "gamma": list(np.logspace(math.log10(svm_gamma_min), math.log10(svm_gamma_max), 4)),
                              'kernel': ['rbf', 'linear']}

    hyperparameters["dt"] = {"max_depth": list(np.linspace(dt_max_depth_min, dt_max_depth_max, 10, dtype=int))}
    hyperparameters["knn"] = {"n_neighbors": list(range(knn_n_neighbors_min, knn_n_neighbors_max + 1)),
                              "weights": ['uniform', 'distance']}  # KNN的超参数


    np.random.seed(123)

    # 储存模型得分和最优参数
    model_data = {}
    # 模型1：逻辑回归分类
    model_LR = LogisticRegression(max_iter=2000)
    # 模型2：SVM分类
    model_SVM = SVC(kernel='rbf', probability=True, gamma='auto')
    # 模型3：决策树分类
    model_dt = DecisionTreeClassifier()
    # 模型4：线性判别分析
    model_lda = LinearDiscriminantAnalysis(solver='svd')
    # 模型5：K近邻分类
    model_knn = KNeighborsClassifier()

    for i in range(iter_num):
        # 逻辑回归
        param_grid_lr = hyperparameters['lr']
        grid_search_lr = GridSearchCV(model_LR, param_grid_lr, cv=5, scoring='f1-score', n_jobs=-1)
        grid_search_lr.fit(x_train, y_train)
        scores_lr = grid_search_lr.best_score_
        best_param_lr = grid_search_lr.best_params_
        model_data['LR'] = [scores_lr, best_param_lr]

        # SVM
        param_grid_svm = hyperparameters['svm']
        grid_search_svm = GridSearchCV(model_SVM, param_grid_svm, cv=5, scoring='f1-score', n_jobs=-1)
        grid_search_svm.fit(x_train, y_train)
        scores_svm = grid_search_svm.best_score_
        best_param_svm = grid_search_svm.best_params_
        model_data['SVM'] = [scores_svm, best_param_svm]


        # 决策树
        param_grid_dt = hyperparameters['dt']
        grid_search_dt = GridSearchCV(model_dt, param_grid_dt, cv=5, scoring='f1-score', n_jobs=-1)
        grid_search_dt.fit(x_train, y_train)
        scores_dt = grid_search_dt.best_score_
        best_param_dt = grid_search_dt.best_params_
        model_data['DT'] = [scores_dt, best_param_dt]


        # 线性判别分析
        scores = cross_val_score(model_lda, x_train, y_train, cv=5, scoring='f1-score', n_jobs=-1)
        scores_lda = np.mean(scores)
        model_data['LDA'] = [scores_lda, {"solver": 'svd'}]

        # K近邻
        param_grid_knn = hyperparameters['knn']
        grid_search_knn = GridSearchCV(model_knn, param_grid_knn, cv=5, scoring='f1-score', n_jobs=-1)
        grid_search_knn.fit(x_train, y_train)
        scores_knn = grid_search_knn.best_score_
        best_param_knn = grid_search_knn.best_params_
        model_data['KNN'] = [scores_knn, best_param_knn]

    return model_data


# 数据预处理
def data_preprocessing(data, data_test):

    X_train = data.drop(['label'], axis=1)
    y_train = data['label']

    X_test = data_test.drop(['label'], axis=1)
    y_test = data_test['label']

  
    x_train = StandardScaler().fit_transform(X_train)
    x_test = StandardScaler().fit_transform(X_test)
    return x_train, x_test, y_train, y_test


def model_ensemble(model_data_sorted, n, x_train, y_train, x_test, y_test):
    
    weak_model = []
 
    weak_model_param = []
   
    model = []
 
    for i in range(n):
        weak_model.append(model_data_sorted[i][0])
        weak_model_param.append(model_data_sorted[i][1][1])
    for i in range(n):
        if weak_model[i] == 'LR':
            model_lr = LogisticRegression(**weak_model_param[i])
            model.append(('LR', model_lr))
        elif weak_model[i] == 'SVM':
            model_svc = SVC( probability=True, **weak_model_param[i])
            model.append(('SVM', model_svc))
        elif weak_model[i] == 'DT':
            model_dt = DecisionTreeClassifier(**weak_model_param[i])
            model.append(('DT', model_dt))
        elif weak_model[i] == 'LDA':
            model_lda = LinearDiscriminantAnalysis()
            model.append(('LDA', model_lda))
        elif weak_model[i] == 'KNN': 
            model_knn = KNeighborsClassifier(**weak_model_param[i])
            model.append(('KNN', model_knn))


    # 弱分类器集成
    model_ensemble = VotingClassifier(estimators=model, voting='hard', n_jobs=-1)
    s = cross_val_score(model_ensemble, x_train, y_train, cv=5, scoring='recall', n_jobs=-1)
    print(f"训练集平局召回率分数：{np.mean(s)}")
    model_ensemble.fit(x_train, y_train)

    # 预测
    y_pred = model_ensemble.predict(x_test)

    # 模型评估
    # 分类报告
    class_report = classification_report(y_test, y_pred, digits=4)
    print(class_report)

    # 计算并输出测试集上的 F1 分数
    f1_test = f1_score(y_test, y_pred)
    print("F1 Score on Test Set:", f1_test)

    # 计算混淆矩阵
    confusion_matrix_1 = pd.crosstab(y_test, y_pred, rownames=['True'], colnames=['Predicted'], normalize='index')
    confusion_matrix_1 = confusion_matrix_1 * 100

    plt.style.use('seaborn-whitegrid')
    plt.rcParams['font.family'] = 'serif'

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

    sns.heatmap(confusion_matrix_1, annot=True, cmap='YlGnBu', fmt='.2f',
                cbar=True, square=True, ax=ax)

    ax.set_title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    ax.set_xlabel('Predicted Labels', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Labels', fontsize=14, fontweight='bold')

    ax.tick_params(axis='both', which='major', labelsize=12)
    
    cbar = ax.collections[0].colorbar
    cbar.set_label('Percentage (%)', fontsize=12, fontweight='bold')

    for t in ax.texts:
        t.set_text(t.get_text() + "%")

    plt.tight_layout()

    plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')

    plt.show()

    # 打印混淆矩阵
    print('--Confusion Matrix--')
    print(confusion_matrix_1)

    fig, ax = plt.subplots(figsize=(12, 8), dpi=300)

    x = np.arange(len(y_test))

    ax.scatter(x, y_pred, c='#1f77b4', label='Predicted', alpha=0.7, marker='o', s=50, edgecolors='white')
    ax.scatter(x, y_test, c='#2ca02c', label='True', alpha=0.7, marker='^', s=50, edgecolors='white')

    ax.legend(fontsize=12, loc='best', frameon=True, edgecolor='black')

    ax.set_xlabel('Sample Index', fontsize=14, fontweight='bold')
    ax.set_ylabel('Class Label', fontsize=14, fontweight='bold')
    ax.set_title('Comparison of Predicted vs True Labels', fontsize=16, fontweight='bold', pad=20)

    ax.tick_params(axis='both', which='major', labelsize=12)

    ax.grid(True, linestyle='--', alpha=0.7)

    y_min, y_max = min(min(y_pred), min(y_test)), max(max(y_pred), max(y_test))
    ax.set_ylim(y_min - 0.5, y_max + 0.5)
    ax.set_yticks(np.arange(int(y_min), int(y_max) + 1, 1))

    plt.tight_layout()

    plt.savefig('predicted_vs_true_labels.png', dpi=300, bbox_inches='tight')

    plt.show()

    fpr, tpr, _ = roc_curve(y_test, y_pred)
    roc_auc = auc(fpr, tpr)

    plt.style.use('seaborn-whitegrid')
    sns.set_style("whitegrid")
    plt.rcParams['font.family'] = 'serif'

    fig, ax = plt.subplots(figsize=(10, 8), dpi=300)

    ax.plot(fpr, tpr, color='#ff7f0e', lw=2.5,
            label=f'ROC curve (AUC = {roc_auc:.4f})')

    ax.plot([0, 1], [0, 1], color='#1f77b4', lw=2, linestyle='--',
            label='Random Classifier')

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate', fontsize=14, fontweight='bold')
    ax.set_ylabel('True Positive Rate', fontsize=14, fontweight='bold')
    ax.set_title('Receiver Operating Characteristic (ROC) Curve',
                 fontsize=16, fontweight='bold', pad=20)

    ax.legend(loc="lower right", fontsize=12, frameon=True, fancybox=True, framealpha=0.8,
              edgecolor='black')

    ax.grid(True, linestyle='--', alpha=0.7)

    ax.tick_params(axis='both', which='major', labelsize=12)

    ax.text(0.05, 0.95, f'AUC = {roc_auc:.4f}', transform=ax.transAxes,
            fontsize=14, verticalalignment='top', bbox=dict(boxstyle='round,pad=0.5',
                                                            fc='white', ec='gray', alpha=0.8))

    plt.tight_layout()

    plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')

    plt.show()



if __name__ == '__main__':
    np.random.seed(42)
    data = pd.read_csv('../data_v2.0/train_cascade.csv', header=0)
    data_test = pd.read_csv('../data_v2.0/test_cascade_resampled.csv', header=0)

    x_train, x_test, y_train, y_test = data_preprocessing(data,data_test)
    model_data = model_select(x_train, y_train, iter_num=10)
    model_data_sorted = sorted(model_data.items(), key=lambda x: x[1][0], reverse=True)
    start_time = time.time()
    model_ensemble(model_data_sorted, 5, x_train, y_train, x_test, y_test)

    print(model_data)
    end_time = time.time()
    elapsed_time = end_time - start_time
  
    print(f"Elapsed time: {elapsed_time} seconds")

log_file.close()
