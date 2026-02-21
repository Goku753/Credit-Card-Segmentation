import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

# Load data
df = pd.read_csv("data/CC_GENERAL.csv")
df.drop("CUST_ID", axis=1, inplace=True)
df.fillna(df.mean(), inplace=True)

# Scaling
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df)

# Elbow method
inertia = []

for k in range(1, 11):
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
# Final model with k=4
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels
df["Cluster"] = clusters

print(df["Cluster"].value_counts())

# Plot
plt.figure()
plt.plot(range(1, 11), inertia)
plt.xlabel("Number of Clusters (k)")
plt.ylabel("Inertia")
plt.title("Elbow Method")
plt.show()
# Final KMeans with k=4
kmeans = KMeans(n_clusters=4, random_state=42)
clusters = kmeans.fit_predict(X_scaled)

# Add cluster labels to original data
df["Cluster"] = clusters

print(df["Cluster"].value_counts())
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Apply PCA
pca = PCA(n_components=2)
X_pca = pca.fit_transform(X_scaled)

# Plot clusters
plt.figure()
plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["Cluster"])
plt.xlabel("PCA 1")
plt.ylabel("PCA 2")
plt.title("Customer Segments (PCA Visualization)")
plt.show()
from sklearn.metrics import silhouette_score
import joblib

# Silhouette Score
score = silhouette_score(X_scaled, df["Cluster"])
print("Silhouette Score:", score)

# Save model
joblib.dump(kmeans, "kmeans_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("Model saved successfully!")
