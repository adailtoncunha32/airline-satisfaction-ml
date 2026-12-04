"""Análise exploratória dos dados (EDA): estatísticas e gráficos para o relatório."""

import logging

import matplotlib

matplotlib.use("Agg")  # desenha em ficheiro, sem abrir janelas (funciona em servidores)
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

from airline_satisfaction import config, data  # noqa: E402

logger = logging.getLogger(__name__)


# --------------------------------------------------------------------------
# Estatísticas
# --------------------------------------------------------------------------
def split_feature_types(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Separa as colunas de entrada em numéricas e categóricas.

    Returns:
        (colunas numéricas, colunas categóricas), sem o alvo e sem as colunas a remover.
    """
    features = df.drop(columns=[config.TARGET, *config.DROP_COLUMNS], errors="ignore")
    numeric = features.select_dtypes(include="number").columns.tolist()
    categorical = features.select_dtypes(exclude="number").columns.tolist()
    return numeric, categorical


def missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Conta os valores em falta por coluna (só as colunas que têm algum)."""
    counts = df.isna().sum()
    result = pd.DataFrame({"em_falta": counts, "percentagem": counts / len(df) * 100})
    return result[result["em_falta"] > 0].sort_values("em_falta", ascending=False)


def class_balance(df: pd.DataFrame) -> pd.Series:
    """Proporção (%) de cada classe da variável-alvo."""
    return df[config.TARGET].value_counts(normalize=True) * 100


def count_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.Series:
    """Conta outliers por coluna com a regra do IQR (fora de Q1 - 1,5*IQR e Q3 + 1,5*IQR)."""
    q1 = df[columns].quantile(0.25)
    q3 = df[columns].quantile(0.75)
    iqr = q3 - q1
    outside = (df[columns] < q1 - 1.5 * iqr) | (df[columns] > q3 + 1.5 * iqr)
    return outside.sum().sort_values(ascending=False)


# --------------------------------------------------------------------------
# Gráficos
# --------------------------------------------------------------------------
def save_figure(fig: Figure, name: str) -> None:
    """Guarda a figura em reports/figures/ e liberta a memória."""
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = config.FIGURES_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    logger.info("Gráfico guardado: %s", path.name)


def plot_class_balance(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(6, 4))
    sns.countplot(data=df, x=config.TARGET, ax=ax)
    ax.set_title("Distribuição da variável-alvo")
    ax.set_xlabel("Satisfação")
    ax.set_ylabel("N.º de passageiros")
    save_figure(fig, "01_distribuicao_alvo.png")


def plot_numeric_boxplots(df: pd.DataFrame, columns: list[str]) -> None:
    fig, axes = plt.subplots(1, len(columns), figsize=(4 * len(columns), 4))
    for ax, column in zip(axes, columns, strict=True):
        sns.boxplot(y=df[column], ax=ax)
        ax.set_title(column)
    fig.suptitle("Outliers nas variáveis numéricas contínuas")
    save_figure(fig, "02_boxplots_outliers.png")


def plot_correlation(df: pd.DataFrame, columns: list[str]) -> None:
    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(df[columns].corr(), cmap="coolwarm", center=0, ax=ax)
    ax.set_title("Correlação entre variáveis numéricas")
    save_figure(fig, "03_correlacao.png")


# --------------------------------------------------------------------------
# Execução
# --------------------------------------------------------------------------
def run_eda() -> None:
    """Executa a análise completa sobre o conjunto de treino."""
    df = data.load_train()
    numeric, categorical = split_feature_types(df)

    logger.info("Amostras: %d | Variáveis de entrada: %d", len(df), len(numeric) + len(categorical))
    logger.info("Numéricas (%d): %s", len(numeric), numeric)
    logger.info("Categóricas (%d): %s", len(categorical), categorical)
    logger.info("Valores em falta:\n%s", missing_values(df))
    logger.info("Balanceamento das classes (%%):\n%s", class_balance(df).round(2))

    continuous = [
        "Age",
        "Flight Distance",
        "Departure Delay in Minutes",
        "Arrival Delay in Minutes",
    ]
    logger.info("Outliers (regra IQR):\n%s", count_outliers_iqr(df, continuous))

    plot_class_balance(df)
    plot_numeric_boxplots(df, continuous)
    plot_correlation(df, numeric)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_eda()
