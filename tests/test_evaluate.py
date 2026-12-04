"""Testes da avaliação."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from airline_satisfaction.evaluate import compute_metrics, feature_importance
from airline_satisfaction.train import build_pipeline


def test_compute_metrics_previsao_perfeita():
    y = [0, 1, 1, 0]
    metrics = compute_metrics(y, y, [0.1, 0.9, 0.8, 0.2])
    assert all(value == 1.0 for value in metrics.values())


def test_feature_importance_devolve_nomes_das_colunas():
    X = pd.DataFrame(
        {
            "Age": [30, 45, 22, 50],
            "Gender": ["Male", "Female", "Female", "Male"],
            "Customer Type": ["Loyal Customer", "disloyal Customer"] * 2,
            "Type of Travel": ["Business travel", "Personal Travel"] * 2,
            "Class": ["Eco", "Business", "Eco Plus", "Eco"],
        }
    )
    y = [0, 1, 1, 0]
    model = build_pipeline(RandomForestClassifier(n_estimators=5, random_state=0), ["Age"])
    model.fit(X, y)

    importances = feature_importance(model)

    assert "Age" in importances.index
