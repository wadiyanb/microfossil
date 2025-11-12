import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split

# Load and preprocess data
data = pd.read_csv("tooth-data.csv")
data = data.iloc[2:].drop([355])  # Remove descriptive rows and missing row
modded_data = data.iloc[:, [2,3,4,5]]  # Select numeric columns
modded_data = modded_data.replace('?', np.nan).astype(float)
modded_data = modded_data.dropna()

# Scale the data
scaler = StandardScaler()
scaled_data = scaler.fit_transform(modded_data)

# KMeans clustering
kmeans = KMeans(n_clusters=2, random_state=123)
kmeans_labels = kmeans.fit_predict(scaled_data)

# SVM classification
# First use KMeans labels as ground truth
X_train, X_test, y_train, y_test = train_test_split(
    scaled_data, kmeans_labels, test_size=0.3, random_state=123
)

svm = SVC(kernel='linear', random_state=123)
svm.fit(X_train, y_train)
svm_pred = svm.predict(X_test)

# Create comparison plots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

# Plot KMeans results
ax1.scatter(scaled_data[:, 0], scaled_data[:, 1], c=kmeans_labels, cmap='viridis')
ax1.set_title('KMeans Clustering')
ax1.set_xlabel('Feature 1')
ax1.set_ylabel('Feature 2')

# Plot SVM results
ax2.scatter(X_test[:, 0], X_test[:, 1], c=svm_pred, cmap='viridis')
ax2.set_title('SVM Classification')
ax2.set_xlabel('Feature 1')
ax2.set_ylabel('Feature 2')

plt.show()

# Print comparison metrics
print("KMeans cluster distribution:")
print(pd.Series(kmeans_labels).value_counts())

print("\nSVM Classification Report:")
print(classification_report(y_test, svm_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, svm_pred))