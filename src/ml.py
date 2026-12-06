"""Feature Engineering für Vortrag 2: klassische ML-Methoden für Zeitreihen."""
import numpy as np
import pandas as pd
from dateutil.easter import easter

from src.evaluation import rmse


def make_features(y, lags=(1, 2, 3, 12, 24), fenster=(3, 12),
                  trend=True, monat=True, ostern=True):
    """Baut aus einer Monatsreihe eine Feature-Tabelle, die nur die Vergangenheit nutzt.

    Zeile t enthält nur Werte bis einschließlich t−1 sowie Kalenderwissen über t.
    Am Anfang entstehen fehlende Werte (NaN), weil dort noch keine Vergangenheit existiert.
    """
    X = pd.DataFrame(index=y.index)

    # Lags: der Wert vor k Monaten
    for k in lags:
        X[f"lag_{k}"] = y.shift(k)

    # Gleitende Kennzahlen, um einen Monat verschoben (nur Vergangenheit)
    vergangenheit = y.shift(1)
    for w in fenster:
        X[f"mittel_{w}"] = vergangenheit.rolling(w).mean()
        X[f"std_{w}"] = vergangenheit.rolling(w).std()

    # Linearer Trend: 0, 1, 2, ...
    if trend:
        X["trend"] = np.arange(len(y), dtype=float)

    # Kalendermonat als Dummies (Januar ist die Referenz)
    if monat:
        for m in range(2, 13):
            X[f"monat_{m}"] = (y.index.month == m).astype(float)

    # 1, wenn der Ostersonntag in diesem Monat liegt
    if ostern:
        X["ostern"] = [float(easter(d.year).month == d.month) for d in y.index]

    return X

ZIELE = ("niveau", "saisondiff")


def trainieren(modell, y, feature_args=None, ziel="niveau"):
    """Passt ein scikit-learn-kompatibles Modell auf die Features von y an.

    ziel = "niveau":     das Modell lernt y_t direkt.
    ziel = "saisondiff": das Modell lernt y_t − y_{t−12} (Veränderung zum Vorjahresmonat).
    Zeilen mit fehlenden Werten (Anfang der Reihe) werden entfernt.
    """
    if ziel not in ZIELE:
        raise ValueError(f"ziel muss eines von {ZIELE} sein, nicht {ziel!r}.")
    feature_args = feature_args or {}
    X = make_features(y, **feature_args)
    z = y if ziel == "niveau" else y - y.shift(12)
    daten = pd.concat([X, z.rename("ziel")], axis=1).dropna()
    modell.fit(daten.drop(columns="ziel"), daten["ziel"])
    return modell


def rekursive_prognose(modell, y_hist, horizont=24, feature_args=None, ziel="niveau"):
    """Prognostiziert horizont Monate nach dem Ende von y_hist, einen Monat nach dem anderen.

    Jede Prognose wird an die Reihe angehängt und dient im nächsten Schritt als Lag-Wert.
    Es werden nur y_hist und die eigenen Prognosen verwendet.
    """
    if ziel not in ZIELE:
        raise ValueError(f"ziel muss eines von {ZIELE} sein, nicht {ziel!r}.")
    feature_args = feature_args or {}
    y = y_hist.copy()
    zukunft = pd.date_range(y.index[-1], periods=horizont + 1, freq="MS")[1:]
    for t in zukunft:
        y.loc[t] = np.nan
        x_t = make_features(y, **feature_args).loc[[t]]
        p = float(modell.predict(x_t)[0])
        if ziel == "saisondiff":
            p += y.loc[t - pd.DateOffset(months=12)]
        y.loc[t] = p
    return y.loc[zukunft].rename("prognose")

# Rolling Origin (Festlegung 7): 7 Ursprünge innerhalb der Trainingsdaten, Horizont 24 Monate
URSPRUENGE = pd.date_range("2016-08-01", "2022-08-01", freq="12MS")
HORIZONT = 24


def rolling_origin(modell_fabrik, y, feature_args=None, ziel="niveau",
                   urspruenge=URSPRUENGE, horizont=HORIZONT):
    """RMSE je Ursprung: Anpassung auf y bis zum Ursprung, rekursive Prognose der folgenden Monate.

    modell_fabrik ist eine Funktion, die bei jedem Aufruf ein neues, untrainiertes Modell liefert.
    Gibt eine Series (Index: Ursprung, Wert: RMSE) zurück.
    """
    ergebnisse = {}
    for u in urspruenge:
        historie = y.loc[:u]
        wahr = y.loc[u:].iloc[1:horizont + 1]
        if len(wahr) < horizont:
            raise ValueError(f"Nach dem Ursprung {u:%m/%Y} fehlen Daten für {horizont} Monate.")
        modell = trainieren(modell_fabrik(), historie, feature_args, ziel)
        prognose = rekursive_prognose(modell, historie, horizont, feature_args, ziel)
        ergebnisse[u] = rmse(wahr, prognose)
    return pd.Series(ergebnisse, name="rmse")