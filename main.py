import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix

# 1. Load dataset
df = pd.read_csv('cc_150_balanced.csv') 

# 2. Feature selection 
features = ["Time","V1","V2","V3","V4","V5","V6","V7","V8","V9",
            "V10","V11","V12","V13","V14","V15","V16","V17","V18","V19",
            "V20","V21","V22","V23","V24","V25","V26","V27","V28","Amount"]

X = df[features]
y = df['Class']

# 3. Feature scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 4. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42
)

# 5. Train Logistic Regression
model = LogisticRegression()
model.fit(X_train, y_train)

# 6. Predict and evaluate
y_pred = model.predict(X_test)
print("\n Classification Report:")
print(classification_report(y_test, y_pred, digits=4))

# 7. Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(
    cm, annot=True, fmt='d', cmap='Blues',
    xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud']
)
plt.title('Confusion Matrix')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()

# 8. Analyze each row in the CSV
print("\n Row-by-Row Predictions:")
all_predictions = model.predict(X_scaled)

for i, pred in enumerate(all_predictions):
    features_dict = df.iloc[i][features].to_dict()
    actual = "Fraudulent" if df.iloc[i]['Class'] == 1 else "Legit"
    predicted = "Fraudulent" if pred == 1 else "Legit"
    print(f"Row {i} → Features {features_dict} → Actual: {actual}, Predicted: {predicted}")
