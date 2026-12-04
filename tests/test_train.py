"""Testes da construção dos modelos."""

import pandas as pd
from sklearn.linear_model import LogisticRegression

from airline_satisfaction.train import build_pipeline, numeric_columns


def test_numeric_columns_ignora_texto():
    X = pd.DataFrame({"Age": [30], "Gender": ["Male"], "Class": ["Eco"]})
    assert numeric_columns(X) == ["Age"]


def test_build_pipeline_tem_preprocessamento_e_modelo():
    pipeline = build_pipeline(LogisticRegression(), ["Age"])
    assert list(pipeline.named_steps) == ["preprocessamento", "modelo"]
