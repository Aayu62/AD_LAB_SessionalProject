import pandas as pd
import matplotlib.pyplot as plt

purchase_df = pd.read_csv("../output/gold_cleaned.csv")
price_df = pd.read_csv("../data/Daily.csv")

purchase_df['Datetime'] = pd.to_datetime(purchase_df['Datetime'])
purchase_df['Month'] = purchase_df['Datetime'].dt.to_period('M')
monthly_purchase = purchase_df.groupby('Month')['Quantity'].sum().reset_index()
monthly_purchase['Month'] = monthly_purchase['Month'].astype(str)

price_df['Date'] = pd.to_datetime(price_df['Date'])
price_df['Month'] = price_df['Date'].dt.to_period('M')
price_df['USD'] = price_df['USD'].replace(',', '', regex=True)
price_df['USD'] = pd.to_numeric(price_df['USD'], errors='coerce')
monthly_price = price_df.groupby('Month')['USD'].mean().reset_index()
monthly_price = monthly_price.rename(columns={'USD': 'GoldPrice'})
monthly_price['Month'] = monthly_price['Month'].astype(str)

merged_df = pd.merge(monthly_purchase, monthly_price, on='Month', how='inner')
print(merged_df.head())
merged_df = merged_df.sort_values('Month')

fig, ax1 = plt.subplots()
ax1.set_xlabel("Month")
ax1.set_ylabel("Gold Purchase Quantity")
ax1.plot(merged_df['Month'], merged_df['Quantity'], color='blue', label='Quantity', linewidth=2)
ax1.tick_params(axis='x', rotation=45)
ax2 = ax1.twinx()
ax2.set_ylabel("Gold Price (USD)")
ax2.plot(merged_df['Month'], merged_df['GoldPrice'], color='red', label='Gold Price', linewidth=2)
ax1.legend(loc='upper left')
ax2.legend(loc='upper right')

plt.title("Gold Price vs Gold Purchase Trend")
plt.show()