"""Avaliação final do melhor modelo no conjunto de teste (dados nunca vistos)."""

import logging

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import (  # noqa: E402
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline  # noqa: E402

from airline_satisfaction import config, data, features, split  # noqa: E402
from airline_satisfaction.eda import save_figure  # noqa: E402

logger = logging.getLogger(__name__)

CLASS_NAMES = ["Neutro/insatisfeito", "Satisfeito"]


def load_test_set() -> tuple[pd.DataFrame, pd.Series]:
    """Recria exatamente o mesmo conjunto de teste (mesma semente → mesma divisão)."""
    df = features.add_features(features.clean(data.load_all()))
    X, y = features.split_xy(df)
    _, _, X_test, _, _, y_test = split.split_train_val_test(X, y)
    return X_test, y_test


def compute_metrics(y_true, y_pred, y_proba) -> dict[str, float]:
    """Métricas de classificação no conjunto de teste."""
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred)),
        "recall": float(recall_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
    }


def feature_importance(model: Pipeline, top: int = 15) -> pd.Series:
    """Importância de cada variável (só para modelos de árvores, como o Random Forest)."""
    names = model.named_steps["preprocessamento"].get_feature_names_out()
    importances = model.named_steps["modelo"].feature_importances_
    return pd.Series(importances, index=names).sort_values(ascending=False).head(top)


def plot_confusion_matrix(model: Pipeline, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay.from_estimator(
        model, X_test, y_test, display_labels=CLASS_NAMES, cmap="Blues", ax=ax
    )
    ax.set_title("Matriz de confusão (conjunto de teste)")
    save_figure(fig, "04_matriz_confusao.png")


def plot_roc_curve(model: Pipeline, X_test, y_test) -> None:
    fig, ax = plt.subplots(figsize=(6, 5))
    RocCurveDisplay.from_estimator(model, X_test, y_test, ax=ax)
    ax.plot([0, 1], [0, 1], linestyle="--", color="grey", label="Modelo aleatório")
    ax.set_title("Curva ROC (conjunto de teste)")
    ax.legend()
    save_figure(fig, "05_curva_roc.png")


def plot_feature_importance(importances: pd.Series) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.sort_values().plot.barh(ax=ax)
    ax.set_title("As 15 variáveis mais importantes (Random Forest)")
    ax.set_xlabel("Importância (redução média de impureza)")
    save_figure(fig, "06_importancia_variaveis.png")


def run_evaluation() -> None:
    """Fase 7: avaliar uma única vez no teste e gerar os gráficos interpretativos."""
    model = joblib.load(config.BEST_MODEL_FILE)
    X_test, y_test = load_test_set()

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = compute_metrics(y_test, y_pred, y_proba)
    logger.info("Métricas no teste:\n%s", pd.Series(metrics).round(4).to_string())
    logger.info(
        "Relatório por classe:\n%s",
        classification_report(y_test, y_pred, target_names=CLASS_NAMES, digits=4),
    )

    plot_confusion_matrix(model, X_test, y_test)
    plot_roc_curve(model, X_test, y_test)

    importances = feature_importance(model)
    logger.info("Variáveis mais importantes:\n%s", importances.round(4).to_string())
    plot_feature_importance(importances)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_evaluation()
