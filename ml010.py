import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix

data = load_breast_cancer()
X = data.data
y = data.target

X = StandardScaler().fit_transform(X)

kmeans = KMeans(n_clusters=2, random_state=42)
clusters = kmeans.fit_predict(X)

pca = PCA(n_components=2)
X_pca = pca.fit_transform(X)

print("Classification report ")
print(f"{classification_report(y,clusters)}")

print("Confusion matrix")
print(confusion_matrix(y, clusters))

centers = pca.transform(kmeans.cluster_centers_)

plt.scatter(X_pca[:,0], X_pca[:,1], c=clusters, cmap="viridis")

plt.scatter(centers[:,0], centers[:,1], c="red", s=200, marker="X", label = "Centroid")
plt.title("KMeans")
plt.show()