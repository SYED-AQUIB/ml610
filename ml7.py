import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score


def linear_regression(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Linear Regression R2 Score:",
          r2_score(y_test, y_pred))

    plt.scatter(X_test, y_test)
    plt.plot(X_test, y_pred, color="red")
    plt.title("Linear Regression")
    plt.show()


def polynomial_regression(X, y):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = make_pipeline(
        PolynomialFeatures(degree=2),
        LinearRegression()
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print("Polynomial Regression R2 Score:",
          r2_score(y_test, y_pred))

    plt.scatter(X_test, y_test)
    plt.scatter(X_test, y_pred, color="red")
    plt.title("Polynomial Regression")
    plt.show()

housing = fetch_california_housing()

X = housing.data[:, [2]]
y = housing.target

linear_regression(X, y)

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"

cols = ["mpg","cylinders","displacement","horsepower",
        "weight","acceleration","model_year",
        "origin","car_name"]

data = pd.read_csv(url,
                   sep=r"\s+",
                   names=cols,
                   na_values="?")

data.dropna(inplace=True)

X = data[["displacement"]]
y = data["mpg"]

polynomial_regression(X, y)