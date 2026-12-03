"""Configuração central do projeto: caminhos, reprodutibilidade e colunas do dataset."""

from pathlib import Path

# --------------------------------------------------------------------------
# Caminhos
# --------------------------------------------------------------------------
# config.py -> airline_satisfaction -> src -> raiz do projeto
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"              # dados originais (só leitura)
PROCESSED_DIR = DATA_DIR / "processed"  # dados limpos gerados pelo código
MODELS_DIR = ROOT_DIR / "models"        # modelos treinados (.joblib)
FIGURES_DIR = ROOT_DIR / "reports" / "figures"  # gráficos para o relatório

TRAIN_FILE = RAW_DIR / "train.csv"
TEST_FILE = RAW_DIR / "test.csv"

# --------------------------------------------------------------------------
# Reprodutibilidade
# --------------------------------------------------------------------------
RANDOM_STATE = 42  # semente fixa: os mesmos dados dão sempre os mesmos resultados

# --------------------------------------------------------------------------
# Dados
# --------------------------------------------------------------------------
TARGET = "satisfaction"  # coluna que o modelo vai aprender a prever

# Colunas sem valor preditivo:
# - "Unnamed: 0": índice antigo guardado no CSV (o pandas dá-lhe este nome por não ter cabeçalho)
# - "id": identificador único do passageiro (não diz nada sobre a satisfação)
DROP_COLUMNS = ["Unnamed: 0", "id"]