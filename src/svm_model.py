import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score

df = pd.read_csv("../data/Daily.csv")

df['Date'] = pd.to_datetime(df['Date'])
df['USD'] = pd.to_numeric(df['USD'], errors='coerce')
df = df.dropna()
df = df.sort_values('Date')

df['NextPrice'] = df['USD'].shift(-1)
df['Target'] = (df['NextPrice'] > df['USD']).astype(int)
df = df.dropna()

X = df[['USD']]
y = df['Target']

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = SVC()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("Model Accuracy:", accuracy)