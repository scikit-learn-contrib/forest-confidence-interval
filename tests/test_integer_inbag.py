import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from sklearn.ensemble import RandomForestRegressor

import forestci as fci


@pytest.mark.parametrize("dtype", [np.uint8, np.int8, np.uint16, np.int16])
@pytest.mark.parametrize("memory_constrained", [False, True])
@pytest.mark.parametrize("weighted", [False, True])
def test_integer_inbag_matches_float_counts(dtype, memory_constrained,
                                            weighted):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(64, 4))
    y = X[:, 0] * 3 + X[:, 1]
    forest = RandomForestRegressor(n_estimators=7, random_state=42).fit(X, y)
    if weighted:
        p = np.ones(len(X))
        p[:2] = len(X) / 2
        p /= p.sum()
        counts = rng.multinomial(len(X), p, size=7).T
        assert counts.max() > 11
        for j, tree in enumerate(forest.estimators_):
            tree.fit(X, y, sample_weight=counts[:, j].astype(float))
    else:
        counts = fci.calc_inbag(len(X), forest)
    small_counts = counts.astype(dtype)
    before = small_counts.copy()
    kwargs = dict(calibrate=False, memory_constrained=memory_constrained,
                  memory_limit=.005)
    expected = fci.random_forest_error(
        forest, X.shape, X[:7], inbag=counts.astype(float), **kwargs
    )
    actual = fci.random_forest_error(
        forest, X.shape, X[:7], inbag=small_counts, **kwargs
    )
    assert_allclose(actual, expected)
    assert_array_equal(small_counts, before)
