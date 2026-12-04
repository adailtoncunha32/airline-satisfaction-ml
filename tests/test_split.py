"""Testes da divisão treino/validação/teste."""

import pandas as pd
import pytest

from airline_satisfaction.split import split_train_val_test


def make_xy() -> tuple[pd.DataFrame, pd.Series]:
    """1000 linhas, 40% da classe 1."""
    X = pd.DataFrame({"a": range(1000)})
    y = pd.Series([0] * 600 + [1] * 400)
    return X, y


def test_split_proporcoes_70_15_15():
    X_train, X_val, X_test, *_ = split_train_val_test(*make_xy())
    assert len(X_train) == 700
    assert len(X_val) == 150
    assert len(X_test) == 150


def test_split_mantem_proporcao_das_classes():
    *_, y_train, y_val, y_test = split_train_val_test(*make_xy())
    for parte in (y_train, y_val, y_test):
        assert parte.mean() == pytest.approx(0.4, abs=0.02)
