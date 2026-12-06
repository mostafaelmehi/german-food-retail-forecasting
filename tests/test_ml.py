"""Tests für src/ml.py: Die Features dürfen keine Informationen aus der Zukunft enthalten."""
import numpy as np
import pandas as pd

from src.ml import make_features, rekursive_prognose, rolling_origin, trainieren


def _reihe(n=60):
    """Kleine künstliche Monatsreihe 0, 1, 2, ... zum Nachrechnen."""
    index = pd.date_range("2000-01-01", periods=n, freq="MS")
    return pd.Series(np.arange(n, dtype=float), index=index)


def test_features_kennen_keine_zukunft():
    y = _reihe()
    y_geaendert = y.copy()
    y_geaendert.iloc[30:] = 999.0  # die "Zukunft" ab Monat 30 komplett verändern

    X = make_features(y)
    X_geaendert = make_features(y_geaendert)

    # Bis einschließlich Monat 30 darf sich keine einzige Zeile ändern
    pd.testing.assert_frame_equal(X.iloc[:31], X_geaendert.iloc[:31])


def test_lag_und_mittel_rechnen_richtig():
    y = _reihe()
    X = make_features(y)
    assert X["lag_1"].iloc[10] == y.iloc[9]
    assert X["lag_12"].iloc[20] == y.iloc[8]
    assert X["mittel_3"].iloc[10] == y.iloc[7:10].mean()


def test_ostern_genau_einmal_pro_jahr():
    X = make_features(_reihe(120))
    assert (X["ostern"].groupby(X.index.year).sum() == 1).all()
    

def _trend_saison(n=96):
    """Reihe ohne Rauschen: Trend plus festes Saisonmuster."""
    index = pd.date_range("2000-01-01", periods=n, freq="MS")
    muster = np.array([0, -3, 1, 2, 0, 1, 3, 2, 0, 1, 4, 9], dtype=float)
    werte = 80 + 0.1 * np.arange(n) + np.resize(muster, n)
    return pd.Series(werte, index=index)


def test_rekursive_prognose_trifft_reihe_ohne_rauschen():
    from sklearn.linear_model import LinearRegression

    y = _trend_saison()
    hist, zukunft = y.iloc[:72], y.iloc[72:]
    args = dict(lags=(), fenster=(), ostern=False)  # nur Trend und Monat

    modell = trainieren(LinearRegression(), hist, args, ziel="niveau")
    p = rekursive_prognose(modell, hist, horizont=24, feature_args=args, ziel="niveau")

    assert p.index.equals(zukunft.index)
    np.testing.assert_allclose(p.to_numpy(), zukunft.to_numpy(), atol=1e-6)


def test_rekursive_prognose_mit_saisondifferenz():
    from sklearn.linear_model import LinearRegression

    y = _trend_saison()
    hist, zukunft = y.iloc[:72], y.iloc[72:]
    args = dict(lags=(), fenster=(), monat=False, ostern=False)  # nur Trend

    modell = trainieren(LinearRegression(), hist, args, ziel="saisondiff")
    p = rekursive_prognose(modell, hist, horizont=24, feature_args=args, ziel="saisondiff")

    np.testing.assert_allclose(p.to_numpy(), zukunft.to_numpy(), atol=1e-6)    

def test_rolling_origin_ohne_rauschen_fehlerfrei():
    from sklearn.linear_model import LinearRegression

    y = _trend_saison(120)
    urspruenge = pd.date_range("2005-12-01", "2007-12-01", freq="12MS")
    args = dict(lags=(), fenster=(), ostern=False)

    fehler = rolling_origin(LinearRegression, y, args, urspruenge=urspruenge, horizont=24)

    assert list(fehler.index) == list(urspruenge)
    assert (fehler < 1e-6).all()


def test_rolling_origin_braucht_genug_daten_nach_dem_ursprung():
    import pytest
    from sklearn.linear_model import LinearRegression

    y = _trend_saison(96)
    with pytest.raises(ValueError):
        rolling_origin(LinearRegression, y, urspruenge=[y.index[-5]], horizont=24)    