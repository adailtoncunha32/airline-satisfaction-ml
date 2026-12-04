"""Pré-processamento: limpeza por linha, separação X/y e transformações ajustadas."""

import logging

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from airline_satisfaction import config

logger = logging.getLogger(__name__)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Limpeza sem fuga de dados: só usa informação da própria linha.

    - remove colunas sem valor preditivo (índice e id);
    - preenche Arrival Delay em falta com o Departure Delay do mesmo voo.
    """
    df = df.drop(columns=config.DROP_COLUMNS, errors="ignore").copy()

    missing = df[config.ARRIVAL_DELAY].isna().sum()
    df[config.ARRIVAL_DELAY] = df[config.ARRIVAL_DELAY].fillna(df[config.DEPARTURE_DELAY])
    logger.info("Imputados %d valores de '%s'", missing, config.ARRIVAL_DELAY)

    return df


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separa as variáveis de entrada (X) do alvo (y), com y binário (1 = satisfeito)."""
    X = df.drop(columns=[config.TARGET])
    y = (df[config.TARGET] == config.POSITIVE_CLASS).astype(int)
    return X, y


def build_preprocessor(numeric_columns: list[str]) -> ColumnTransformer:
    """Cria o transformador por tipo de coluna (ajustado mais tarde, só com o treino)."""
    preprocessor = ColumnTransformer(
        transformers=[
            ("numericas", StandardScaler(), numeric_columns),
            (
                "nominais",
                OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False),
                config.NOMINAL_COLUMNS,
            ),
            ("ordinais", OrdinalEncoder(categories=config.CLASS_ORDER), config.ORDINAL_COLUMNS),
        ],
        verbose_feature_names_out=False,
    )
    preprocessor.set_output(transform="pandas")
    return preprocessor


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Cria variáveis novas a partir das existentes (sem fuga de dados: só usa a própria linha)."""
    df = df.copy()
    df["Delay Recovered"] = df[config.DEPARTURE_DELAY] - df[config.ARRIVAL_DELAY]

    ratings = df[config.SERVICE_COLUMNS].replace(0, np.nan)  # 0 = não aplicável
    df["Service Mean"] = ratings.mean(axis=1).fillna(0)
    return df
