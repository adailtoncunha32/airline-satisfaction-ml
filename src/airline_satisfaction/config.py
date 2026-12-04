"""Configuração central do projeto: caminhos, reprodutibilidade e colunas do dataset."""

from pathlib import Path

# --------------------------------------------------------------------------
# Caminhos
# --------------------------------------------------------------------------
# config.py -> airline_satisfaction -> src -> raiz do projeto
ROOT_DIR = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT_DIR / "data"
RAW_DIR = DATA_DIR / "raw"  # dados originais (só leitura)
PROCESSED_DIR = DATA_DIR / "processed"  # dados limpos gerados pelo código
MODELS_DIR = ROOT_DIR / "models"  # modelos treinados (.joblib)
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

POSITIVE_CLASS = "satisfied"  # classe codificada como 1

# Tipos de variáveis categóricas (decididos na EDA)
NOMINAL_COLUMNS = ["Gender", "Customer Type", "Type of Travel"]
ORDINAL_COLUMNS = ["Class"]
CLASS_ORDER = [["Eco", "Eco Plus", "Business"]]  # do mais baixo para o mais alto

# Imputação: Arrival Delay em falta recebe o Departure Delay do mesmo voo (correlação ~0,96)
DEPARTURE_DELAY = "Departure Delay in Minutes"
ARRIVAL_DELAY = "Arrival Delay in Minutes"

# Notas de serviço (escala 1-5; 0 = não aplicável)
SERVICE_COLUMNS = [
    "Inflight wifi service",
    "Departure/Arrival time convenient",
    "Ease of Online booking",
    "Gate location",
    "Food and drink",
    "Online boarding",
    "Seat comfort",
    "Inflight entertainment",
    "On-board service",
    "Leg room service",
    "Baggage handling",
    "Checkin service",
    "Inflight service",
    "Cleanliness",
]

# Divisão dos dados (70% treino / 15% validação / 15% teste)
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# --------------------------------------------------------------------------
# Modelação
# --------------------------------------------------------------------------
CV_FOLDS = 5  # validação cruzada estratificada em 5 partes
SCORING = "f1"  # métrica usada para escolher os hiperparâmetros
N_ITER = 8  # combinações testadas na busca aleatória do Random Forest
BEST_MODEL_FILE = MODELS_DIR / "melhor_modelo.joblib"
