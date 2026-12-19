# Customer segmentation analysis — adapted from the original academic project
import argparse
from pathlib import Path

# Import Libraries
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score

from scipy.cluster.hierarchy import linkage, dendrogram


# Load the Dataset
parser = argparse.ArgumentParser(description="Compare K-Means and hierarchical customer segmentation")
parser.add_argument("--data", type=Path, default=Path(__file__).with_name("sample_transactions.csv"), help="Transaction CSV (defaults to synthetic sample)")
args = parser.parse_args()
df = pd.read_csv(args.data)

print("\nShape of the dataset:")
print(df.shape)

print("\nTop five rows:")
print(df.head())

print("\nBottom five rows:")
print(df.tail())

print("\nDataset information:")
df.info()

print("\nDescriptive statistics:")
print(df.describe())


# Data Cleaning
print("\nMissing values:")
print(df.isnull().sum())

print("\nTotal missing values:")
print(df.isnull().sum().sum())

print("\nDuplicate records before cleaning:")
print(df.duplicated().sum())

df = df.drop_duplicates()

print("\nDuplicate records after cleaning:")
print(df.duplicated().sum())


# Convert InvoiceDate to datetime
df["InvoiceDate"] = pd.to_datetime(
    df["InvoiceDate"],
    errors="coerce"
)

print("\nData types after converting InvoiceDate:")
print(df.dtypes)


# Create a return indicator
df["IsReturn"] = (
    (df["Quantity"] < 0) |
    (df["LineTotal"] < 0)
).astype(int)

print("\nReturn indicator:")
print(df[["Quantity", "LineTotal", "IsReturn"]].head())


# Exploratory Data Analysis
numerical_columns = [
    "Quantity",
    "UnitPrice",
    "DiscountPercent",
    "LineTotal",
    "CustomerAge",
]


# Histograms
df[numerical_columns].hist(
    figsize=(12, 9),
    bins=20
)

plt.suptitle("Distribution of Numerical Variables")
plt.tight_layout()
plt.show()


# Boxplots
plt.figure(figsize=(12, 7))

df[numerical_columns].boxplot()

plt.title("Boxplots of Numerical Variables")
plt.ylabel("Value")
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()


# Correlation Matrix
correlation_matrix = df[numerical_columns].corr()

print("\nCorrelation matrix:")
print(correlation_matrix)

plt.figure(figsize=(8, 6))

plt.imshow(
    correlation_matrix,
    cmap="coolwarm",
    vmin=-1,
    vmax=1
)

plt.colorbar(label="Correlation coefficient")

plt.xticks(
    range(len(numerical_columns)),
    numerical_columns,
    rotation=45,
    ha="right"
)

plt.yticks(
    range(len(numerical_columns)),
    numerical_columns
)

for row in range(len(numerical_columns)):
    for column in range(len(numerical_columns)):
        plt.text(
            column,
            row,
            round(
                correlation_matrix.iloc[row, column],
                2
            ),
            ha="center",
            va="center"
        )

plt.title("Correlation Matrix")
plt.tight_layout()
plt.show()


# Data Transformation
customer_df = (
    df.groupby("CustomerID")
    .agg(
        TransactionCount=("InvoiceNo", "nunique"),
        TotalSpend=("LineTotal", "sum"),
        AverageOrderValue=("LineTotal", "mean"),
        AverageDiscount=("DiscountPercent", "mean"),
        CustomerAge=("CustomerAge", "median"),
        ReturnRate=("IsReturn", "mean")
    )
    .reset_index()
)

print("\nCustomer-level dataset:")
print(customer_df.head())

print("\nShape of the customer-level dataset:")
print(customer_df.shape)

print("\nCustomer-level descriptive statistics:")
print(customer_df.describe())


# Feature Selection and Standardisation
features = [
    "TransactionCount",
    "TotalSpend",
    "AverageOrderValue",
    "AverageDiscount",
    "CustomerAge",
    "ReturnRate"
]

X = customer_df[features]

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

print("\nSelected features:")
print(features)

print("\nFirst five scaled records:")
print(X_scaled[:5])


# Elbow Method
ks = range(1, 11)
inertias = []

for k in ks:
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    model.fit(X_scaled)
    inertias.append(model.inertia_)

plt.figure(figsize=(7, 5))

plt.plot(
    list(ks),
    inertias,
    marker="o"
)

plt.title("Elbow Method")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Inertia")
plt.tight_layout()
plt.show()

# Select the number of clusters
selected_k = 2

print("\nSelected number of clusters:")
print(selected_k)

# Silhouette Analysis
silhouette_results = []

for k in range(2, 9):
    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels
    )

    silhouette_results.append(
        [k, score]
    )

silhouette_df = pd.DataFrame(
    silhouette_results,
    columns=[
        "Number of Clusters",
        "Silhouette Score"
    ]
)

print("\nSilhouette scores:")
print(silhouette_df)

plt.figure(figsize=(7, 5))

plt.plot(
    silhouette_df["Number of Clusters"],
    silhouette_df["Silhouette Score"],
    marker="o"
)

plt.title("Silhouette Scores")
plt.xlabel("Number of clusters (K)")
plt.ylabel("Silhouette score")
plt.tight_layout()
plt.show()


# Select Two Clusters
selected_k = 2

print("\nSelected number of clusters:")
print(selected_k)

selected_score = silhouette_df.loc[
    silhouette_df["Number of Clusters"] == selected_k,
    "Silhouette Score"
].iloc[0]

print("\nSilhouette score for two clusters:")
print(selected_score)


# K-Means Clustering
kmeans = KMeans(
    n_clusters=selected_k,
    n_init=10,
    random_state=42
)

customer_df["KMeansCluster"] = (
    kmeans.fit_predict(X_scaled)
)

kmeans_score = silhouette_score(
    X_scaled,
    customer_df["KMeansCluster"]
)

print("\nK-Means silhouette score:")
print(kmeans_score)

print("\nK-Means cluster counts:")
print(
    customer_df["KMeansCluster"]
    .value_counts()
    .sort_index()
)


# Convert Cluster Centres to Original Scale
centres = scaler.inverse_transform(
    kmeans.cluster_centers_
)

centres_df = pd.DataFrame(
    centres,
    columns=features
)

centres_df.index.name = "Cluster"

print("\nK-Means cluster centres:")
print(centres_df.round(2))


# Visualise K-Means Clusters
plt.figure(figsize=(8, 6))

plt.scatter(
    customer_df["TotalSpend"],
    customer_df["TransactionCount"],
    c=customer_df["KMeansCluster"]
)

plt.title("K-Means Customer Clusters")
plt.xlabel("Total Spend")
plt.ylabel("Transaction Count")
plt.tight_layout()
plt.show()

# Hierarchical Clustering
linked_data = linkage(
    X_scaled,
    method="ward"
)

plt.figure(figsize=(12, 6))

dendrogram(
    linked_data,
    truncate_mode="lastp",
    p=30
)

plt.title("Hierarchical Clustering Dendrogram")
plt.xlabel("Customer Groups")
plt.ylabel("Distance")
plt.tight_layout()
plt.show()
plt.close()

hierarchical = AgglomerativeClustering(
    n_clusters=selected_k,
    linkage="ward"
)

customer_df["HierarchicalCluster"] = (
    hierarchical.fit_predict(X_scaled)
)

hierarchical_score = silhouette_score(
    X_scaled,
    customer_df["HierarchicalCluster"]
)

print("\nHierarchical silhouette score:")
print(hierarchical_score)

print("\nHierarchical cluster counts:")
print(
    customer_df["HierarchicalCluster"]
    .value_counts()
    .sort_index()
)


# Model Comparison
comparison = pd.DataFrame(
    {
        "Model": [
            "K-Means",
            "Hierarchical Clustering"
        ],
        "Silhouette Score": [
            kmeans_score,
            hierarchical_score
        ]
    }
)

print("\nModel comparison:")
print(comparison)


# Customer Profiles
cluster_profiles = (
    customer_df
    .groupby("KMeansCluster")[features]
    .mean()
    .round(2)
)

cluster_counts = (
    customer_df
    .groupby("KMeansCluster")
    .size()
)

cluster_profiles.insert(
    0,
    "CustomerCount",
    cluster_counts
)

print("\nK-Means customer profiles:")
print(cluster_profiles)


# Customers with Assigned Cluster Labels
print("\nCustomers with assigned clusters:")
print(
    customer_df[
        [
            "CustomerID",
            "TransactionCount",
            "TotalSpend",
            "AverageOrderValue",
            "AverageDiscount",
            "CustomerAge",
            "ReturnRate",
            "KMeansCluster",
            "HierarchicalCluster"
        ]
    ].head(10)
)

print("\nAnalysis complete.")