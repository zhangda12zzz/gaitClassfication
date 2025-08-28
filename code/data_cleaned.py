import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

data = pd.read_csv('../data/data.csv')

missing_values = data.isnull().sum()
print("缺失值情况:\n", missing_values)

if missing_values.sum() > 0:
    print("存在缺失值，请处理后继续。")
    data = data.dropna()  
 else:
    print("无缺失值，继续处理。")

data['label'] = data['label'].replace('PD', 1)
data['label'] = data['label'].replace('HC', 0)
columns_to_drop = ['gender', 'age', 'height', 'weight']
data_cleaned = data.drop(columns=columns_to_drop)
print(data_cleaned.columns.shape)

labels = data_cleaned['label']
features = data_cleaned.drop('label', axis=1)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)

data_cleaned_scaled = pd.DataFrame(scaled_features, columns=features.columns)
data_cleaned_scaled['label'] = labels

print(data_cleaned_scaled.columns.shape)

train_data, test_data = train_test_split(data_cleaned_scaled, test_size=0.3, random_state=42, stratify=data_cleaned_scaled['label'])

train_data.to_csv('../data/train.csv', index=False)

test_data.to_csv('../data/test.csv', index=False)
