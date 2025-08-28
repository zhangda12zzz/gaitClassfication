import pandas as pd
from imblearn.over_sampling import SMOTE

data_df = pd.read_csv('../data/test_only_ensemble_2.csv')

X = data_df.drop('label', axis=1)
y = data_df['label']

smote = SMOTE(random_state=42)
X_resampled, y_resampled = smote.fit_resample(X, y)

print("原始训练集形状：", X.shape, y.shape)
print("过采样后训练集形状：", X_resampled.shape, y_resampled.shape)

resampled_df = pd.concat([pd.DataFrame(X_resampled), pd.Series(y_resampled)], axis=1)

resampled_df.to_csv('../data/test_only_ensemble_resampled2.csv', index=False)
