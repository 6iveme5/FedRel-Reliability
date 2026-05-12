from __future__ import annotations

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures


def polynomial_calibrate(source: np.ndarray, target: np.ndarray, degree: int = 3) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64).reshape(-1, 1)
    target = np.asarray(target, dtype=np.float64)
    poly = PolynomialFeatures(degree=degree)
    x_poly = poly.fit_transform(source)
    model = LinearRegression().fit(x_poly, target)
    return model.predict(x_poly)


def isotonic_calibrate(source: np.ndarray, target: np.ndarray) -> np.ndarray:
    source = np.asarray(source, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    model = IsotonicRegression(out_of_bounds="clip")
    return model.fit_transform(source, target)
