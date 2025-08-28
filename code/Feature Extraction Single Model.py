import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.svm import SVC
from xgboost import XGBClassifier

data = pd.read_csv('../data_v2.0/data_smote.csv', header=0)
#print(data.isnull().sum())  # 检查缺失值

X = data.drop(['label'], axis=1)
feature_names = X.columns
y = data['label']

# 数据标准化（假设 X 和 y 已定义）
scaler = StandardScaler()
X_scale = scaler.fit_transform(X)


# 构建基分类器
base_clf = DecisionTreeClassifier()

# 定义超参数网格
param_grid = {
    'n_estimators': [50, 100, 200, 500],
    'learning_rate': [0.01, 0.1, 1],
    'estimator__max_depth': [1, 2, 3, 4, 5],  # 调整基分类器的深度
    'algorithm': ['SAMME', 'SAMME.R']  # 两种算法选择
}

# 使用GridSearchCV优化参数
grid_search = GridSearchCV(AdaBoostClassifier(estimator=base_clf, random_state=42),
                           param_grid, cv=5, n_jobs=-1)
grid_search.fit(X_scale, y)

# 获取最佳模型
best_model = grid_search.best_estimator_

# 评估模型
print("最佳参数:", grid_search.best_params_)

# 结果：{'algorithm': 'SAMME.R', 'estimator__max_depth': 5, 'learning_rate': 1, 'n_estimators': 500}


# 定义支持向量机模型
model_SVC = SVC()

# 定义参数网格，C 和 gamma 的取值范围
param_grid_svc = {
    'C': [0.1, 1, 10],
    'gamma': [0.001, 0.01, 0.1, 1],
    'kernel': ['rbf', 'poly', 'sigmoid']
}

# 使用 GridSearchCV 进行网格搜索
grid_search_svc = GridSearchCV(estimator=model_SVC, param_grid=param_grid_svc, cv=5, scoring='f1',
                               n_jobs=-1)

# 进行拟合训练
grid_search_svc.fit(X_scale, y)

# 输出最佳参数
print("Best parameters for SVC:", grid_search_svc.best_params_)

# 输出最佳模型在验证集上的得分
print("Best F1 score for SVC:", grid_search_svc.best_score_)

#结果：Best parameters for SVC: {'C': 10, 'gamma': 0.01, 'kernel': 'rbf'}
#     Best F1 score for SVC: 0.9921980568266411

# 定义随机森林模型
model_rf = RandomForestClassifier(random_state=42)

# 定义参数网格，n_estimators 和 max_depth 的取值范围
param_grid_rf = {
    'n_estimators': [50, 100, 200, 500],  # 决策树的数量
    'max_depth': [None, 5, 10, 20],  # 树的最大深度
    'min_samples_split': [2, 5, 10],  # 内部节点再划分所需最小样本数
    'min_samples_leaf': [1, 2, 4],  # 叶子节点最少样本数
    'max_features': ['None', 'sqrt', 'log2']  # 在每个分裂中考虑的特征数量
}

# 使用 GridSearchCV 进行网格搜索
grid_search_rf = GridSearchCV(estimator=model_rf, param_grid=param_grid_rf, cv=5, scoring='f1', n_jobs=-1)

# 进行拟合训练
grid_search_rf.fit(X_scale, y)

# 输出最佳参数
print("Best parameters for Random Forest:", grid_search_rf.best_params_)

# 输出最佳模型在验证集上的得分
print("Best F1 score for Random Forest:", grid_search_rf.best_score_)

# 结果：Best parameters for Random Forest: {'max_depth': None, 'max_features': 'log2', 'min_samples_leaf': 1, 'min_samples_split': 2, 'n_estimators': 200}
#  Best F1 score for Random Forest: 0.9896368702588031

# 定义 XGBoost 模型
model_xgb = XGBClassifier(random_state=42, eval_metric='logloss', tree_method='hist', device='cuda')

# 定义参数网格，n_estimators 和 max_depth 的取值范围
param_grid_xgb = {
    'n_estimators': [50, 100, 200, 500],  # 树的数量         500
    'max_depth': [3, 5, 10, 20],  # 树的最大深度            3
    'learning_rate': [0.01, 0.1, 0.2, 0.3],  # 学习率       0.1
    'subsample': [0.6, 0.8, 1.0],  # 每棵树使用的样本比例
    'colsample_bytree': [0.6, 0.8, 1.0],  # 每棵树使用的特征比例     1
    'min_child_weight': [1, 3, 5],  # 最小的叶子节点样本权重和       1
    'gamma': [0, 0.1, 0.3, 0.5],  # 节点分裂所需的最小损失函数下降值        0.1
}

# 使用 GridSearchCV 进行网格搜索
grid_search_xgb = GridSearchCV(estimator=model_xgb, param_grid=param_grid_xgb, cv=5, scoring='f1', n_jobs=-1)

# 进行拟合训练
grid_search_xgb.fit(X_scale, y)

# 输出最佳参数
print("Best parameters for XGBoost:", grid_search_xgb.best_params_)

# 输出最佳模型在验证集上的得分
print("Best F1 score for XGBoost:", grid_search_xgb.best_score_)



