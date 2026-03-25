import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans

df = pd.read_csv("../output/gold_cleaned.csv")

customer_df = df.groupby('UserID').agg({
    'Price(USD)': 'mean',   
    'Quantity': 'sum'       
}).reset_index()

customer_df['TotalAmount'] = customer_df['Price(USD)'] * customer_df['Quantity']
print(customer_df.head())
X = customer_df[['Price(USD)', 'TotalAmount']]

kmeans = KMeans(n_clusters=3, random_state=42)
customer_df['Cluster'] = kmeans.fit_predict(X)

plt.figure()
colors = ['red', 'blue', 'green']
for cluster in range(3):
    cluster_data = customer_df[customer_df['Cluster'] == cluster]
    plt.scatter(
        cluster_data['Price(USD)'],
        cluster_data['TotalAmount'],
        color=colors[cluster],
        label=f'Cluster {cluster}'
    )

plt.xlabel("Average Price (USD)")
plt.ylabel("Total Spending")
plt.title("Customer Segmentation using K-Means")
plt.legend()
plt.show()

print("\nCluster Summary:")
print(customer_df.groupby('Cluster')[['Price(USD)', 'TotalAmount']].mean())