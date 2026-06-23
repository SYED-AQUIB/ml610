import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn import tree
import numpy as np


data =load_breast_cancer()
X = data.data
y = data.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

modle=DecisionTreeClassifier(random_state=42)
modle.fit(X_train,y_train)
y_pred=modle.predict(X_test)

accuracy=accuracy_score(y_test,y_pred)
print("Accuracy:",accuracy)

new_sample = X[0].reshape(1, -1)
prediction=modle.predict(new_sample)

if prediction[0] == 0:
    print("Malignant")
else:
    print("Benign")

plt.figure(figsize=(10,6))

tree.plot_tree(modle,filled=True,feature_names=data.feature_names,class_names=data.target_names)
plt.show()