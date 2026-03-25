import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import DBSCAN
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

st.title("💰 Gold Purchase Analysis Dashboard")

# Load data
df = pd.read_csv("output/gold_cleaned.csv")
price_df = pd.read_csv("data/Daily.csv")

# -------------------------------
# SECTION 1: PURCHASE TREND
# -------------------------------
st.header("📊 Monthly Gold Purchase Trend")

df['Datetime'] = pd.to_datetime(df['Datetime'])
monthly_purchase = df.groupby(df['Datetime'].dt.to_period('M'))['Quantity'].sum()

fig1, ax = plt.subplots()
monthly_purchase.plot(ax=ax)
plt.xticks(rotation=45)

st.pyplot(fig1)

# -------------------------------
# SECTION 2: GOLD PRICE TREND
# -------------------------------
st.header("📈 Gold Price Trend")

price_df['Date'] = pd.to_datetime(price_df['Date'])
price_df['USD'] = pd.to_numeric(price_df['USD'], errors='coerce')
price_df['Month'] = price_df['Date'].dt.to_period('M')

monthly_price = price_df.groupby('Month')['USD'].mean()

fig2, ax = plt.subplots()
monthly_price.plot(ax=ax, color='red')
plt.xticks(rotation=45)

st.pyplot(fig2)

# -------------------------------
# SECTION 3: COMBINED ANALYSIS
# -------------------------------
st.header("🔗 Price vs Purchase Analysis")

purchase_df = df.copy()
purchase_df['Month'] = purchase_df['Datetime'].dt.to_period('M')
monthly_purchase = purchase_df.groupby('Month')['Quantity'].sum().reset_index()

monthly_price = price_df.groupby('Month')['USD'].mean().reset_index()
monthly_price.rename(columns={'USD': 'GoldPrice'}, inplace=True)

merged = pd.merge(monthly_purchase, monthly_price, on='Month', how='inner')

fig3, ax1 = plt.subplots()
ax1.plot(merged['Month'].astype(str), merged['Quantity'], color='blue')
ax2 = ax1.twinx()
ax2.plot(merged['Month'].astype(str), merged['GoldPrice'], color='red')

plt.xticks(rotation=45)
st.pyplot(fig3)

# -------------------------------
# SECTION 4: K-MEANS
# -------------------------------
st.header("🤖 Customer Segmentation (K-Means)")

customer_df = df.groupby('UserID').agg({
    'Price(USD)': 'mean',
    'Quantity': 'sum'
}).reset_index()

customer_df['TotalAmount'] = customer_df['Price(USD)'] * customer_df['Quantity']

X = customer_df[['Price(USD)', 'TotalAmount']]

kmeans = KMeans(n_clusters=3, random_state=42)
customer_df['Cluster'] = kmeans.fit_predict(X)

fig4, ax = plt.subplots()
colors = ['red', 'blue', 'green']

for i in range(3):
    data = customer_df[customer_df['Cluster'] == i]
    ax.scatter(data['Price(USD)'], data['TotalAmount'], color=colors[i])

st.pyplot(fig4)

# -------------------------------
# SECTION 5: DBSCAN
# -------------------------------
st.header("🚨 Gold Price Outliers (DBSCAN)")

price_df_clean = price_df.dropna()
X = price_df_clean[['USD']]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

db = DBSCAN(eps=0.01, min_samples=5)
price_df_clean['Cluster'] = db.fit_predict(X_scaled)

fig5, ax = plt.subplots()
ax.plot(price_df_clean['Date'], price_df_clean['USD'], alpha=0.5)

outliers = price_df_clean[price_df_clean['Cluster'] == -1]
ax.scatter(outliers['Date'], outliers['USD'], color='red')

st.pyplot(fig5)

# -------------------------------
# SECTION 6: SVM
# -------------------------------
st.header("📉 SVM Price Prediction Accuracy")

df_svm = price_df.dropna().sort_values('Date')
df_svm['NextPrice'] = df_svm['USD'].shift(-1)
df_svm['Target'] = (df_svm['NextPrice'] > df_svm['USD']).astype(int)
df_svm = df_svm.dropna()

X = df_svm[['USD']]
y = df_svm['Target']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = SVC()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

st.write("Model Accuracy:", accuracy)