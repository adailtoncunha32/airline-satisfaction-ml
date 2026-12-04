"""Testes do pré-processamento."""

import pandas as pd

from airline_satisfaction import config
from airline_satisfaction.features import add_features, build_preprocessor, clean, split_xy


def make_sample() -> pd.DataFrame:
    """Pequeno DataFrame de exemplo com a estrutura do dataset."""
    return pd.DataFrame(
        {
            "Unnamed: 0": [0, 1],
            "id": [10, 20],
            config.DEPARTURE_DELAY: [15, 0],
            config.ARRIVAL_DELAY: [None, 5],
            config.TARGET: ["satisfied", "neutral or dissatisfied"],
        }
    )


def test_clean_imputa_arrival_com_departure():
    df = clean(make_sample())
    assert df[config.ARRIVAL_DELAY].tolist() == [15, 5]


def test_clean_remove_colunas_sem_valor():
    df = clean(make_sample())
    assert "id" not in df.columns
    assert "Unnamed: 0" not in df.columns


def test_clean_nao_altera_original():
    original = make_sample()
    clean(original)
    assert original[config.ARRIVAL_DELAY].isna().sum() == 1


def test_split_xy_alvo_binario():
    X, y = split_xy(clean(make_sample()))
    assert y.tolist() == [1, 0]
    assert config.TARGET not in X.columns


def test_preprocessor_produz_dataframe_sem_nulos():
    # 1. PREPARAR: uma tabela pequena com as colunas que o pré-processador espera
    X = pd.DataFrame(
        {
            "Age": [30, 45, 22],
            "Gender": ["Male", "Female", "Female"],
            "Customer Type": ["Loyal Customer", "disloyal Customer", "Loyal Customer"],
            "Type of Travel": ["Business travel", "Personal Travel", "Business travel"],
            "Class": ["Eco", "Business", "Eco Plus"],
        }
    )

    # 2. CRIAR a máquina (só com "Age" como coluna numérica)
    preprocessor = build_preprocessor(["Age"])

    # 3. USAR: ligar a máquina (aprender + aplicar)
    resultado = preprocessor.fit_transform(X)

    # 4. VERIFICAR
    assert isinstance(resultado, pd.DataFrame)  # é uma tabela pandas?
    assert resultado.isna().sum().sum() == 0  # ⬅️ TU: não tem valores em falta?


def test_add_features_media_servico_ignora_zeros():
    df = pd.DataFrame({col: [4] for col in config.SERVICE_COLUMNS})
    df.loc[0, config.SERVICE_COLUMNS[0]] = 0  # um serviço "não aplicável"
    df[config.DEPARTURE_DELAY] = [30]
    df[config.ARRIVAL_DELAY] = [10]

    result = add_features(df)

    assert result["Service Mean"].iloc[0] == 4  # o 0 não pode baixar a média
    assert result["Delay Recovered"].iloc[0] == 20
