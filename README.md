# Fouling RF Prediction Project

Projeto para predição da resistência térmica de fouling (`rf`) em trocadores de calor a partir de variáveis operacionais de temperatura e vazão.

## Objetivo

Comparar duas abordagens de modelagem para predição de `rf`:

- Regressão linear convencional (OLS)
- Regressão simbólica

O pipeline inclui:

- resolução automática da base a partir do trocador
- carregamento e padronização das colunas
- validação dos dados
- remoção iterativa de outliers em `rf` via IQR
- split temporal em treino, validação e teste
- ajuste dos modelos
- análise de resíduos
- comparação estatística entre modelos

---

## Estrutura do projeto

```text
fouling_rf_project/
├── configs/
├── data/
│   ├── raw/
│   ├── interim/
│   └── processed/
├── metadata/
├── outputs/
│   ├── metrics/
│   ├── models/
│   ├── plots/
│   ├── predictions/
│   ├── residuals/
│   └── reports/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── pipeline/
│   ├── split/
│   └── utils/
├── tools/
├── main.py
├── requirements.txt
└── README.md