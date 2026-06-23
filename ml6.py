import numpy as np
import matplotlib.pyplot as plt

X = np.array([1, 2, 3, 4, 5, 6, 7, 8])
Y = np.array([1.5, 2.0, 2.5, 3.5, 3.8, 5.0, 5.5, 6.5])

def Locally_Weighted_Regression(x0, X, Y, tau):
    w = np.exp(-(X - x0)**2 / (2 * tau**2))

    X_mat = np.column_stack((np.ones(len(X)), X))
    W = np.diag(w)

    theta = np.linalg.pinv(X_mat.T @ W @ X_mat) @ X_mat.T @ W @ Y

    return np.array([1, x0]) @ theta

tau = 0.5
x_test = np.linspace(min(X), max(X), 100)
y_pred = [Locally_Weighted_Regression(x, X, Y, tau) for x in x_test]

plt.scatter(X, Y, color='red', label='Data Points')
plt.plot(x_test, y_pred, color='blue', label='LWR Curve')

plt.title("Locally Weighted Regression")
plt.xlabel("X")
plt.ylabel("Y")
plt.legend()
plt.grid(True)
plt.show()