"""Carregamento e validação dos dados brutos do projeto."""

import logging
from pathlib import Path

import pandas as pd

from airline_satisfaction import config

logger = logging.getLogger(__name__)


def load_csv(path: Path) -> pd.DataFrame:
    """Lê um ficheiro CSV e valida que contém a coluna-alvo.

    Args:
        path: caminho para o ficheiro CSV.

    Returns:
        DataFrame com os dados do ficheiro.

    Raises:
        FileNotFoundError: se o ficheiro não existir.
        ValueError: se a coluna-alvo não estiver no ficheiro.
    """
    if not path.exists():
        raise FileNotFoundError(
            f"Ficheiro não encontrado: {path}. Descarregue os dados do Kaggle para data/raw/."
        )

    df = pd.read_csv(path)

    if config.TARGET not in df.columns:
        raise ValueError(f"A coluna-alvo '{config.TARGET}' não existe em {path.name}.")

    logger.info("Carregado %s: %d linhas, %d colunas", path.name, df.shape[0], df.shape[1])
    return df


def load_train() -> pd.DataFrame:
    """Carrega o conjunto de treino."""
    return load_csv(config.TRAIN_FILE)


def load_test() -> pd.DataFrame:
    """Carrega o conjunto de teste."""
    return load_csv(config.TEST_FILE)


def load_all() -> pd.DataFrame:
    """Junta o treino e o teste do Kaggle num só conjunto (será redividido 70/15/15)."""
    df = pd.concat([load_train(), load_test()], ignore_index=True)
    logger.info("Conjunto completo: %d linhas", len(df))
    return df


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
    )
    train = load_train()
    test = load_test()
