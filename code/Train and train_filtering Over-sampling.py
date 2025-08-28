import pandas as pd
from imblearn.over_sampling import SMOTE


data_df = pd.read_csv('../data/train.csv')
data_filtered_df = pd.read_csv('../data/train_filtering.csv')


X = data_df.drop('label', axis=1)
y = data_df['label']

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("原始训练集形状：", X.shape, y.shape)
print("过采样后训练集形状：", X_resampled.shape, y_resampled.shape)

# 使用 pd.concat 合并过采样后的特征和标签
resampled_df = pd.concat([pd.DataFrame(X_resampled), pd.Series(y_resampled)], axis=1)

resampled_df.to_csv('../data/train_resampled.csv', index=False)

# filtering
X_filtered = data_filtered_df.drop('label', axis=1)
y_filtered = data_filtered_df['label']

X_filtered_resampled, y_filtered_resampled = smote.fit_resample(X_filtered, y_filtered)

print("原始训练集形状：", X_filtered.shape, y_filtered.shape)
print("过采样后训练集形状：", X_filtered_resampled.shape, y_filtered_resampled.shape)

filtered_resampled_df = pd.concat([pd.DataFrame(X_filtered_resampled), pd.Series(y_filtered_resampled)], axis=1)

filtered_resampled_df.to_csv('../data/train_filtered_resampled.csv', index=False)