import numpy as np
import pytest
from src.polyfit import PolyModel, Scaler, design_legendre, mse

rng = np.random.default_rng(0)
X = rng.uniform(-3, 5, 40)
Y = np.sin(X) + 0.3 * rng.normal(size=40)


def test_scaler_maps_training_range_to_unit_interval():
    s = Scaler.fit(X)
    z = s(X)
    assert z.min() == pytest.approx(-1) and z.max() == pytest.approx(1)


def test_train_error_never_increases_with_degree():
    errs = [mse(Y, PolyModel(d).fit(X, Y).predict(X)) for d in range(0, 15)]
    assert all(b <= a + 1e-10 for a, b in zip(errs, errs[1:]))


def test_noise_free_polynomial_is_fitted_exactly():
    y = 2 - 3 * X + 0.5 * X**3
    m = PolyModel(3).fit(X, y)
    assert mse(y, m.predict(X)) < 1e-12
    xn = np.linspace(-3, 5, 50)
    assert np.allclose(m.predict(xn), 2 - 3 * xn + 0.5 * xn**3, atol=1e-6)


@pytest.mark.parametrize("deg", [1, 2, 4])
def test_matches_numpy_polyfit(deg):
    ours = PolyModel(deg).fit(X, Y).predict(X)
    ref = np.polyval(np.polyfit(X, Y, deg), X)
    assert np.allclose(ours, ref, atol=1e-8)


def test_legendre_equals_monomial_fit_at_low_degree():
    a = PolyModel(5, "legendre").fit(X, Y).predict(X)
    b = PolyModel(5, "monomial").fit(X, Y).predict(X)
    assert np.allclose(a, b, atol=1e-8)


def test_legendre_is_better_conditioned_than_monomials():
    x = np.linspace(-1, 1, 200)
    c_leg = PolyModel(20, "legendre").fit(x, x).cond(x)
    c_mon = PolyModel(20, "monomial").fit(x, x).cond(x)
    assert c_leg < 0.01 * c_mon


def test_legendre_hand_values():
    # P0=1, P1=z, P2=(3z^2-1)/2 at z=0.5 -> 1, 0.5, -0.125
    row = design_legendre(np.array([0.5]), 2)[0]
    assert np.allclose(row, [1, 0.5, -0.125])


def test_matches_sklearn_polynomial_regression():
    from sklearn.preprocessing import PolynomialFeatures
    from sklearn.linear_model import LinearRegression
    z = Scaler.fit(X)(X).reshape(-1, 1)
    sk = LinearRegression().fit(PolynomialFeatures(4).fit_transform(z), Y)
    ref = sk.predict(PolynomialFeatures(4).fit_transform(z))
    assert np.allclose(PolyModel(4).fit(X, Y).predict(X), ref, atol=1e-8)


def test_scaler_uses_training_range_only():
    m = PolyModel(2).fit(X, Y)
    assert (m.scaler.lo, m.scaler.hi) == (X.min(), X.max())
    assert np.isfinite(m.predict(np.array([10.0, -10.0]))).all()   # outside range still works


def test_yacht_csv_shape_and_levels():
    import csv
    from pathlib import Path
    p = Path(__file__).resolve().parents[1] / "data" / "yacht_hydrodynamics.csv"
    rows = list(csv.DictReader(open(p)))
    assert len(rows) == 308 and len(rows[0]) == 7
    vals = np.array([[float(v) for v in r.values()] for r in rows])
    assert np.isfinite(vals).all()
    froude = np.unique(vals[:, 5])
    assert len(froude) == 14 and np.allclose(np.diff(froude), 0.025)
