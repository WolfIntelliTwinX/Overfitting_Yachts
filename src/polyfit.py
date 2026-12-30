"""Core of the project: polynomial least squares in a numerically stable basis.

Everything here is plain NumPy. scikit-learn is never imported in src/.
"""
import numpy as np
from numpy.polynomial import legendre


class Scaler:
    """Maps x linearly to [-1, 1] using the min/max of the *training* inputs."""

    def __init__(self, lo, hi):
        self.lo, self.hi = float(lo), float(hi)

    @classmethod
    def fit(cls, x):
        return cls(np.min(x), np.max(x))

    def __call__(self, x):
        return 2.0 * (np.asarray(x, float) - self.lo) / (self.hi - self.lo) - 1.0


def design_legendre(z, degree):
    """Columns P_0(z) ... P_degree(z). z must already be in [-1, 1]."""
    return legendre.legvander(np.asarray(z, float), degree)


def design_monomial(z, degree):
    """Columns z^0 ... z^degree (ill-conditioned for large degree)."""
    return np.vander(np.asarray(z, float), degree + 1, increasing=True)


def mse(y, yhat):
    return float(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2))


class PolyModel:
    """Least-squares polynomial of a given degree in the Legendre (or monomial) basis."""

    def __init__(self, degree, basis="legendre"):
        self.degree, self.basis = int(degree), basis

    def _design(self, x):
        z = self.scaler(x)
        f = design_legendre if self.basis == "legendre" else design_monomial
        return f(z, self.degree)

    def fit(self, x, y):
        self.scaler = Scaler.fit(x)           # statistics from training data only
        # lstsq uses an SVD: minimum-norm solution even if the design is rank-deficient
        self.coef, *_ = np.linalg.lstsq(self._design(x), np.asarray(y, float), rcond=None)
        return self

    def predict(self, x):
        return self._design(x) @ self.coef

    def cond(self, x):
        """Condition number of the design matrix on x."""
        return float(np.linalg.cond(self._design(x)))
