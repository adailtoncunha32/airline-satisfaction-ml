"""Divisão estratificada dos dados em treino, validação e teste."""

import logging

import pandas as pd
from sklearn.model_selection import train_test_split

from airline_satisfaction import config

logger = logging.getLogger(__name__)


def split_train_val_test(
    X: pd.DataFrame, y: pd.Series
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """Divide em treino/validação/teste (70/15/15), mantendo a proporção das classes.

    Returns:
        X_train, X_val, X_test, y_train, y_val, y_test
    """
    # Corte 1: separa o treino (70%) do resto (30%)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=config.VAL_SIZE + config.TEST_SIZE,
        stratify=y,
        random_state=config.RANDOM_STATE,
    )
    # Corte 2: divide o resto ao meio (validação 15% + teste 15%)
    relative_test = config.TEST_SIZE / (config.VAL_SIZE + config.TEST_SIZE)
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=relative_test,
        stratify=y_temp,
        random_state=config.RANDOM_STATE,
    )

    logger.info("Treino: %d | Validação: %d | Teste: %d", len(X_train), len(X_val), len(X_test))
    return X_train, X_val, X_test, y_train, y_val, y_test
