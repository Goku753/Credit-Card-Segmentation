import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA

# Load model & scaler
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.title("Credit Card Customer Segmentation Dashboard")

uploaded_file = st.file_uploader("Upload Credit Card CSV")

if uploaded_file:
    # Load data
    data = pd.read_csv(uploaded_file)
    cust_id = data["CUST_ID"]
    data = data.drop("CUST_ID", axis=1)
    data = data.fillna(data.mean())

    # Scale & predict
    scaled = scaler.transform(data)
    clusters = kmeans.predict(scaled)

    # Add results
    data["Cluster"] = clusters
    data["CUST_ID"] = cust_id

    # Show table
    st.subheader("Sample Results")
    st.write(data.head())

    # Bar chart
    st.subheader("Cluster Count (Bar Chart)")
    st.bar_chart(data["Cluster"].value_counts())

    # PCA Scatter Plot
    st.subheader("Customer Segments (Color Scatter Plot)")
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(scaled)

    plt.figure()
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=clusters)
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.title("PCA Visualization of Clusters")
    st.pyplot(plt)

    # Pie Chart
    st.subheader("Cluster Distribution (Pie Chart)")
    cluster_counts = data["Cluster"].value_counts()

    plt.figure()
    plt.pie(cluster_counts, labels=cluster_counts.index, autopct='%1.1f%%')
    plt.title("Customer Segments Share")
    st.pyplot(plt)

    # Download button
    st.subheader("Download Result")
    csv = data.to_csv(index=False).encode('utf-8')
    st.download_button(
        label="Download Segmented CSV",
        data=csv,
        file_name="segmented_customers.csv",
        mime="text/csv"
    )
