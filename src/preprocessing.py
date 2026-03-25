import pandas as pd

df = pd.read_csv("../data/jewelry.csv")
print("Original Shape:", df.shape)

df = df[df['Material'].str.lower() == 'gold']
print("After filtering gold:", df.shape)

df['Gender'] = df['Gender'].fillna('M')
df['Gender'] = df['Gender'].replace('', 'M')
df['Gender'] = df['Gender'].replace('f', 'F')
df['Gender'] = df['Gender'].map({'F': 0, 'M': 1})
print("Gender values:\n", df['Gender'].value_counts())

df['Datetime'] = pd.to_datetime(df['Datetime'])
df['Year'] = df['Datetime'].dt.year
df['Month'] = df['Datetime'].dt.month

columns_to_drop = [
    'PurchasedProductID',
    'CategoryID',
    'BrandID',
    'Colour',
    'Stone/Gem'
]
df = df.drop(columns=columns_to_drop, errors='ignore')
df.columns = df.columns.str.strip()

df.to_csv("../output/gold_cleaned.csv", index=False)

print("Cleaned dataset saved!")
print("Final Shape:", df.shape)
print(df.head())