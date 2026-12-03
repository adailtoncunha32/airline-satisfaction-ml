# Airline Passenger Satisfaction – Previsão com Machine Learning

Projeto final da especialização em Inteligência Artificial (Tokio School).
O objetivo é prever se um passageiro ficou **satisfeito** ou **neutro/insatisfeito**
com o voo, a partir do perfil do passageiro, das características da viagem e da
avaliação dos serviços. Um modelo destes ajuda uma companhia aérea a identificar
os serviços que mais pesam na satisfação e a agir antes de perder clientes.

## Dados

- Fonte: [Airline Passenger Satisfaction – Kaggle](https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction)
- Ficheiros: `train.csv` e `test.csv`, com 25 colunas cada
- Variável-alvo: `satisfaction` (classificação binária)

Os dados não estão no repositório. Descarregar o ZIP do Kaggle e extrair
`train.csv` e `test.csv` para `data/raw/`.

## Instalação

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
```

## Como executar

Em construção.

## Estrutura do projeto

```text
data/raw/            dados originais (só leitura)
data/processed/      dados limpos gerados pelo código
models/              modelos treinados
reports/figures/     gráficos para o relatório
src/airline_satisfaction/
    config.py        caminhos e constantes do projeto
tests/               testes automáticos (pytest)
```

## Autor

Adailton Cunha da Silva