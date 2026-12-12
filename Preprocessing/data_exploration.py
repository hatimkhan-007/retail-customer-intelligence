import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns  

df = pd.read_csv("online_retail_II.csv")


print("Dataset Overview:")
print(df.shape)
print("Datatypes:")
print(df.dtypes)

print(f"Missing values:\n{df.isnull().sum()}")

print(f"Duplicated rows: {df.duplicated().sum()}")

print(f"Numerical Statistics:\n{df.describe()}")

print("Invalid Values:")
print("Quantity <= 0:", (df['Quantity'] <= 0).sum())
print("Price <= 0:", (df['Price'] <= 0).sum())

# data conversion
df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

print("Date Range:")
print(f"Start Date: {df['InvoiceDate'].min()}")
print(f"End Date: {df['InvoiceDate'].max()}")

print("Unique Values:")
print(f"Unique Customers: {df['Customer ID'].nunique()}")
print(f"Unique Products: {df['StockCode'].nunique()}")
print(f"Unique Countries: {df['Country'].nunique()}")

#visualization numerical distributions
plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='Quantity', bins=50)
plt.title('Distribution of Quantity')
plt.xlabel('Quantity')
plt.ylabel('Frequency')
plt.show()

plt.figure(figsize=(10, 5))
sns.histplot(data=df, x='Price', bins=50)
plt.title('Distribution of Price')
plt.xlabel('Price')
plt.ylabel('Frequency')
plt.show()

sns.heatmap(df.isnull(), cbar=False, cmap='viridis')
plt.show()

print(df.head())