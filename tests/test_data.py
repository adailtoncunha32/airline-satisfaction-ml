"""Testes do módulo de carregamento de dados."""

from pathlib import Path

import pytest

from airline_satisfaction import config, data

requires_data = pytest.mark.skipif(
    not config.TRAIN_FILE.exists(), reason="dados não descarregados em data/raw/"
)


@requires_data
def test_load_train_tem_coluna_alvo():
    df = data.load_train()
    assert config.TARGET in df.columns
    assert len(df) > 0


def test_load_csv_ficheiro_inexistente_lanca_erro():
    with pytest.raises(FileNotFoundError):
        data.load_csv(Path("nao_existe.csv"))


@requires_data
def test_load_all_junta_treino_e_teste():
    df = data.load_all()
    assert len(df) == len(data.load_train()) + len(data.load_test())
