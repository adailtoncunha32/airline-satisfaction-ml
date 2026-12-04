"""Testes das funções de análise exploratória."""

import pandas as pd

from airline_satisfaction.eda import count_outliers_iqr


def test_count_outliers_iqr_deteta_valor_extremo():
    df = pd.DataFrame({"atraso": [1, 2, 3, 4, 5, 1000]})
    result = count_outliers_iqr(df, ["atraso"])
    assert result["atraso"] == 1
