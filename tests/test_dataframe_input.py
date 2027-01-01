import numpy as np
import numpy.testing as npt
import pytest

import forestci as fci
from sklearn.ensemble import (BaggingClassifier, BaggingRegressor,
                              RandomForestRegressor)

pd = pytest.importorskip("pandas")


@pytest.mark.parametrize("estimator", [
    BaggingRegressor(n_estimators=10, random_state=0),
    BaggingRegressor(n_estimators=10, max_features=0.5, random_state=0),
    BaggingClassifier(n_estimators=10, random_state=0),
    RandomForestRegressor(n_estimators=10, random_state=0),
])
def test_dataframe_gives_same_variance_as_array(estimator):
    rng = np.random.RandomState(0)
    X = rng.normal(size=(40, 4))
    y = (X[:, 0] > 0).astype(int)
    X_df = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    estimator.fit(X_df, y)

    expected = fci.random_forest_error(
        estimator, X.shape, X[:5], calibrate=False)
    result = fci.random_forest_error(
        estimator, X_df.shape, X_df.iloc[:5], calibrate=False)
    npt.assert_allclose(result, expected)
