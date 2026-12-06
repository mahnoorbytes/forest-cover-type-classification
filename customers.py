import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
df=pd.read_csv("mall customers/Mall_Customers.csv")
print(df.head())
print(df.info())
print(df.shape)
print("Missing values",df.isnull().sum())
print("Duplicate values",df.duplicated().sum())
print(df.describe())
plt.figure(figsize=(8,5))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"]
)
plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Annual Income vs Spending Score")
plt.show()
x= df[["Annual Income (k$)", "Spending Score (1-100)"]]
print(x.head())
scaler=StandardScaler()
x_scaled=scaler.fit_transform(x)
print("Scaled data (first 5 rows):")
print(x_scaled[:5])
print("Scaled data shape:", x_scaled.shape)
wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42, n_init=10)
    kmeans.fit(x_scaled)
    wcss.append(kmeans.inertia_)
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(range(1, 11), wcss, marker="o")
ax.set_xlabel("Number of Clusters")
ax.set_ylabel("WCSS")
ax.set_title("Elbow Method")
fig.tight_layout()
plt.show()
kmeans = KMeans(n_clusters=5, random_state=42, n_init=10)
df["Cluster"] = kmeans.fit_predict(x_scaled)
print(df[["Annual Income (k$)", "Spending Score (1-100)", "Cluster"]].head(10))
print("\nCustomers in each cluster:")
print(df["Cluster"].value_counts().sort_index())
plt.figure(figsize=(8, 5))
plt.scatter(
    df["Annual Income (k$)"],
    df["Spending Score (1-100)"],
    c=df["Cluster"],
    cmap="viridis"
)

plt.xlabel("Annual Income (k$)")
plt.ylabel("Spending Score (1-100)")
plt.title("Customer Segmentation using K-Means")
plt.colorbar(label="Cluster")
plt.show()
average_spending = df.groupby("Cluster")["Spending Score (1-100)"].mean()
print("Average Spending Score per Cluster:")
print(average_spending.round(2))
