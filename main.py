import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    mean_squared_error, root_mean_squared_error, mean_absolute_error,
    accuracy_score, confusion_matrix, classification_report
)

df = pd.read_csv('archive/train_CLEAN.csv')
df_model = df.drop(['PassengerId', 'Name'], axis=1)

X = df_model.drop('Transported', axis=1)
y = df_model['Transported']

X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.4, random_state=42)

X_test, X_val, y_test, y_val = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

print(f"Размеры выборок: Обучающая {len(X_train)}, Тестовая {len(X_test)}, Валидационная {len(X_val)}")


X_reg = df_model.drop('Age', axis=1)
y_reg = df_model['Age']
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(X_reg, y_reg, test_size=0.2, random_state=42)

lin_model = LinearRegression()
lin_model.fit(X_train_r, y_train_r)
y_pred_r = lin_model.predict(X_test_r)

ridge_model = Ridge(alpha=1.0)
ridge_model.fit(X_train_r, y_train_r)
y_pred_ridge = ridge_model.predict(X_test_r)

print("\n--- РЕЗУЛЬТАТЫ РЕГРЕССИИ ---")
print(f"Base Linear Regression RMSE: {root_mean_squared_error(y_test_r, y_pred_r):.4f}")
print(f"Ridge Regression (Улучшенная) RMSE: {root_mean_squared_error(y_test_r, y_pred_ridge):.4f}")


log_model = LogisticRegression(max_iter=1000)
log_model.fit(X_train, y_train)

y_val_pred = log_model.predict(X_val)
print("\n--- РЕЗУЛЬТАТЫ КЛАССИФИКАЦИИ (Валидация) ---")
print(f"Accuracy on Validation: {accuracy_score(y_val, y_val_pred):.4f}")

y_test_pred = log_model.predict(X_test)
print(f"Accuracy on Test: {accuracy_score(y_test, y_test_pred):.4f}")

cm = confusion_matrix(y_test, y_test_pred)
print("\nОтчет о классификации:")
print(classification_report(y_test, y_test_pred))

plt.figure(figsize=(6,4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix')
plt.ylabel('Истинные значения')
plt.xlabel('Предсказанные значения')
plt.show()