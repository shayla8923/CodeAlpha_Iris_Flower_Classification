import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

df = pd.read_csv("C:/Program Files/CodeAlpha/Task-1/Iris.csv")
print(df)
print(df.head())
print(df.tail())
print(df.columns)
print(df.info())
print(df.describe())
print(df.isnull().sum())
print(df["Species"].value_counts())

# scatter plot
plt.figure(figsize=(8,5))
plt.scatter(df["PetalLengthCm"],df["PetalWidthCm"])
plt.title("Petal Length vs Petal Width")
plt.xlabel("Petal Length")
plt.ylabel("Petal Width")
plt.show()

# bar plot
df["Species"].value_counts().plot(kind="bar")
plt.title("Species Count")
plt.xlabel("Species")
plt.ylabel("Count")
plt.show()

X = df.drop("Species", axis=1)
y = df["Species"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2,random_state=42)
model = KNeighborsClassifier(n_neighbors=3)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy:", accuracy)
print(classification_report(y_test, y_pred))
print(confusion_matrix(y_test, y_pred))

sample = np.array([[5.1,3.5,1.4,0.2,2.2]])
prediction = model.predict(sample)
print(prediction)