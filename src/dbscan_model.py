import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

df = pd.read_csv("../data/Daily.csv")

df['Date'] = pd.to_datetime(df['Date'])
df['USD'] = pd.to_numeric(df['USD'], errors='coerce')
df = df.dropna()

X = df[['USD']]
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

dbscan = DBSCAN(eps=0.01, min_samples=5)
df['Cluster'] = dbscan.fit_predict(X_scaled)

plt.figure()
df = df.sort_values('Date')
plt.plot(df['Date'], df['USD'], linewidth=1, alpha=0.7, label='Gold Price')

outliers = df[df['Cluster'] == -1]
plt.scatter(outliers['Date'], outliers['USD'], color='red', s=25, label='Outliers')
plt.xlabel("Date")
plt.ylabel("Gold Price (USD)")
plt.title("Gold Price Outlier Detection using DBSCAN")
plt.legend()
plt.show()

print("\nOutlier Data Points:")
print(outliers[['Date', 'USD']].head())