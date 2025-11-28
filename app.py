# ---------------------------------------------------
# 🦎 Creature Habitat & Biological Traits Clustering
# ---------------------------------------------------
import streamlit as st
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_score

# ---------------------------------------------------
# Streamlit Page Setup
# ---------------------------------------------------
st.set_page_config(page_title="Creature Clustering App", layout="wide")
st.title("🦎 Creature Habitat & Biological Traits Clustering")
st.write("""
Upload your dataset (CSV or Excel) to automatically perform **unsupervised clustering**
using **K-Means**, **Hierarchical**, and **DBSCAN**.
The app compares their performance and visualizes clusters using **PCA**.
""")

# ---------------------------------------------------
# File Upload Section
# ---------------------------------------------------
uploaded_file = st.file_uploader("📂 Upload your dataset file:", type=["csv", "xlsx"])

if uploaded_file is not None:
    # Load file
    if uploaded_file.name.endswith(".csv"):
        df = pd.read_csv(uploaded_file)
    else:
        df = pd.read_excel(uploaded_file)

    st.subheader("📘 Dataset Preview")
    st.dataframe(df.head())

    # ---------------------------------------------------
    # Data Info
    # ---------------------------------------------------
    st.write("Shape:", df.shape)
    st.write("Missing values per column:")
    st.write(df.isnull().sum())

    # Drop non-numeric columns automatically
    numeric_df = df.select_dtypes(include=np.number)
    if numeric_df.shape[1] < 2:
        st.error("❌ Not enough numeric columns for clustering.")
    else:
        # ---------------------------------------------------
        # Feature Scaling
        # ---------------------------------------------------
        scaler = StandardScaler()
        scaled_data = scaler.fit_transform(numeric_df)

        # ---------------------------------------------------
        # PCA for Visualization
        # ---------------------------------------------------
        pca = PCA(n_components=2)
        pca_data = pca.fit_transform(scaled_data)
        pca_df = pd.DataFrame(pca_data, columns=["PC1", "PC2"])

        # ---------------------------------------------------
        # Run Clustering Algorithms
        # ---------------------------------------------------
        st.subheader("🤖 Running Clustering Algorithms")

        # --- KMeans ---
        kmeans = KMeans(n_clusters=4, random_state=42)
        kmeans_labels = kmeans.fit_predict(scaled_data)
        kmeans_score = silhouette_score(scaled_data, kmeans_labels)

        # --- Hierarchical ---
        hier = AgglomerativeClustering(n_clusters=4)
        hier_labels = hier.fit_predict(scaled_data)
        hier_score = silhouette_score(scaled_data, hier_labels)

        # --- DBSCAN ---
        dbscan = DBSCAN(eps=1.8, min_samples=5)
        db_labels = dbscan.fit_predict(scaled_data)
        mask = db_labels != -1
        if len(set(db_labels)) > 1 and mask.sum() > 1:
            db_score = silhouette_score(scaled_data[mask], db_labels[mask])
        else:
            db_score = 0

        # ---------------------------------------------------
        # Results Summary
        # ---------------------------------------------------
        results = pd.DataFrame({
            "Algorithm": ["K-Means", "Hierarchical", "DBSCAN"],
            "Silhouette Score": [kmeans_score, hier_score, db_score]
        })
        st.subheader("📊 Clustering Performance Comparison")
        st.dataframe(results.sort_values(by="Silhouette Score", ascending=False))

        # Bar Chart
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sns.barplot(x="Algorithm", y="Silhouette Score", data=results, palette="viridis", ax=ax2)
        ax2.set_title("Silhouette Score Comparison")
        st.pyplot(fig2)

        # ---------------------------------------------------
        # Identify Best Algorithm
        # ---------------------------------------------------
        best_algo = results.loc[results["Silhouette Score"].idxmax(), "Algorithm"]
        st.success(f"🏆 Best Performing Algorithm: {best_algo}")

        # Choose labels
        if best_algo == "K-Means":
            labels = kmeans_labels
        elif best_algo == "Hierarchical":
            labels = hier_labels
        else:
            labels = db_labels

        # ---------------------------------------------------
        # Visualization
        # ---------------------------------------------------
        pca_df["Cluster"] = labels
        st.subheader(f"🧩 {best_algo} Cluster Visualization (2D PCA)")
        fig3, ax3 = plt.subplots(figsize=(7, 5))
        sns.scatterplot(data=pca_df, x="PC1", y="PC2", hue="Cluster", palette="tab10", s=50, ax=ax3)
        ax3.set_title(f"{best_algo} Clustering Result (2D PCA Projection)")
        st.pyplot(fig3)

        # ---------------------------------------------------
        # Project Summary
        # ---------------------------------------------------
        st.divider()
        st.subheader("📖 Summary")
        st.markdown(f"""
        - Uploaded dataset contained **{df.shape[0]} samples** and **{df.shape[1]} features**.
        - Non-numeric columns were excluded automatically.
        - Algorithms applied:
            - K-Means  
            - Hierarchical (Agglomerative)  
            - DBSCAN  
        - Dimensionality reduction (PCA) used for 2D visualization.
        - **Best-performing algorithm:** {best_algo}  
        """)
else:
    st.info("👆 Please upload a CSV or Excel file to begin clustering.")
