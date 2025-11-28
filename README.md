##  🧬 Creature Habitat Clustering Project
# 📘 Overview

This project explores unsupervised learning techniques to cluster creatures based on their biological and habitat traits. Using real-world biological data, the notebook identifies natural groupings and patterns among species, helping understand ecological relationships and species similarities.

# 🎯 Objective

To perform feature scaling, dimensionality reduction, and clustering on biological trait data to uncover natural clusters of creatures and interpret their relationships.

# 🧩 Key Techniques

Data Preprocessing – Cleaning, handling missing values, feature scaling

Visualization – Pair plots, heatmaps, histograms, and boxplots to understand distributions and correlations

Dimensionality Reduction –

PCA (Principal Component Analysis) for feature compression

ICA (Independent Component Analysis) for independent signal extraction

Clustering Algorithms –

K-Means Clustering

DBSCAN (Density-Based Spatial Clustering)

Agglomerative Hierarchical Clustering

Cluster Evaluation –

Silhouette Score

Dendrogram Analysis

# 🧮 Libraries Used
pandas
numpy
matplotlib
seaborn
scikit-learn
scipy

# 📂 Dataset

The dataset used is:
Creature_Habitat_Biological_Traits_Clustering.xlsx
It includes biological traits and habitat-related features for various species.
(Ensure the dataset file is placed in the same directory as the notebook.)

# ⚙️ Project Workflow

Import and Inspect Data – Load Excel dataset and explore its structure.

EDA (Exploratory Data Analysis) – Visualize feature relationships and detect outliers.

Feature Scaling – Apply StandardScaler to normalize values.

Dimensionality Reduction – Reduce features using PCA and ICA for better cluster visualization.

Clustering – Apply K-Means, DBSCAN, and Agglomerative methods.

Evaluation – Compare cluster performance using Silhouette Score.

Visualization – Visualize clusters in reduced dimensions.
# Screenshort
<img width="1836" height="875" alt="image" src="https://github.com/user-attachments/assets/b95c50bd-b14c-4819-b6a2-0785eb69fd26" />



# 📊 Results

Optimal number of clusters identified using Elbow Method & Silhouette Analysis.

PCA visualization shows distinct grouping patterns among creatures.

DBSCAN effectively isolates noise and dense clusters.

Hierarchical dendrogram reveals natural cluster hierarchy.
