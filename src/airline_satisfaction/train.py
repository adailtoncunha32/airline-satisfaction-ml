"""Treino e afinação de dois modelos com validação cruzada."""

import logging
import typing

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from airline_satisfaction import config, data, features, split

logger = logging.getLogger(__name__)


def numeric_columns(X: pd.DataFrame) -> list[str]:
    """Colunas numéricas de X (as categóricas são definidas no config)."""
    return X.select_dtypes(include="number").columns.tolist()


def build_pipeline(model, numeric: list[str]) -> Pipeline:
    """Liga o pré-processador ao modelo numa só linha de montagem (evita fuga de dados)."""
    return Pipeline(
        steps=[
            ("preprocessamento", features.build_preprocessor(numeric)),
            ("modelo", model),
        ]
    )


def tune_logistic_regression(X_train, y_train, cv) -> GridSearchCV:
    """Modelo 1: Regressão Logística, afinada com busca em grelha (todas as combinações)."""
    pipeline = build_pipeline(LogisticRegression(max_iter=1000), numeric_columns(X_train))
    grid = {"modelo__C": [0.01, 0.1, 1, 10]}
    search = GridSearchCV(pipeline, grid, cv=cv, scoring=config.SCORING, n_jobs=-1)
    search.fit(X_train, y_train)
    logger.info(
        "Regressão Logística | %s médio (CV): %.4f | %s",
        config.SCORING,
        search.best_score_,
        search.best_params_,
    )
    return search


def tune_random_forest(X_train, y_train, cv) -> RandomizedSearchCV:
    """Modelo 2: Random Forest, afinado com busca aleatória (N combinações ao acaso)."""
    pipeline = build_pipeline(
        RandomForestClassifier(random_state=config.RANDOM_STATE), numeric_columns(X_train)
    )
    distributions = {
        "modelo__n_estimators": [100, 200],
        "modelo__max_depth": [10, 20, None],
        "modelo__min_samples_leaf": [1, 2, 5],
    }
    search = RandomizedSearchCV(
        pipeline,
        distributions,
        n_iter=config.N_ITER,
        cv=cv,
        scoring=config.SCORING,
        random_state=config.RANDOM_STATE,
        n_jobs=-1,
    )
    search.fit(X_train, y_train)
    logger.info(
        "Random Forest | %s médio (CV): %.4f | %s",
        config.SCORING,
        search.best_score_,
        search.best_params_,
    )
    return search


def evaluate_on_validation(name: str, model: Pipeline, X_val, y_val) -> dict:
    """Mede o modelo no conjunto de validação (dados que a afinação nunca viu)."""
    pred = model.predict(X_val)
    proba = model.predict_proba(X_val)[:, 1]
    return {
        "modelo": name,
        "accuracy": accuracy_score(y_val, pred),
        "f1": f1_score(y_val, pred),
        "roc_auc": roc_auc_score(y_val, proba),
    }


def run_training() -> None:
    """Pipeline completo da Fase 6: dados → divisão → afinação → comparação → guardar."""
    df = features.add_features(features.clean(data.load_all()))
    X, y = features.split_xy(df)
    # O teste (3.º e 6.º valores) fica reservado para a Fase 7: não é usado aqui.
    X_train, X_val, _, y_train, y_val, _ = split.split_train_val_test(X, y)

    cv = StratifiedKFold(n_splits=config.CV_FOLDS, shuffle=True, random_state=config.RANDOM_STATE)
    candidates = {
        "Regressão Logística": typing.cast(
            Pipeline, tune_logistic_regression(X_train, y_train, cv).best_estimator_
        ),
        "Random Forest": typing.cast(
            Pipeline, tune_random_forest(X_train, y_train, cv).best_estimator_
        ),
    }

    results = pd.DataFrame(
        [evaluate_on_validation(name, model, X_val, y_val) for name, model in candidates.items()]
    )
    logger.info("Comparação na validação:\n%s", results.round(4).to_string(index=False))

    best_name = results["modelo"].iloc[results["f1"].to_numpy().argmax()]
    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    joblib.dump(candidates[best_name], config.BEST_MODEL_FILE)
    logger.info("Melhor modelo: %s → guardado em %s", best_name, config.BEST_MODEL_FILE.name)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    run_training()
