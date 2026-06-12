# MLP para Detecção de Fraudes Financeiras

Projeto da disciplina de **Inteligência Computacional** (TADS – UFRN) aplicando redes neurais **Perceptron Multicamadas (MLP)** para classificação de transações financeiras fraudulentas.

---

## Sobre o projeto

Desenvolvemos e analisamos experimentalmente modelos MLP sobre o dataset [PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1), uma simulação de transações móveis com dados sintéticos baseados em transações reais. A amostra usada contém **3.000 instâncias** (500 fraudes + 2.500 normais), gerada de forma reprodutível com matrícula como semente aleatória.

O objetivo principal foi entender o comportamento da rede em função de diferentes hiperparâmetros e estratégias de treinamento, não apenas obter o maior F1 possível.

---

## Resultados

| Métrica | Validação cruzada (5-fold, 10 sementes) | Teste final |
|---|---|---|
| Accuracy | 0.9645 | 0.9483 |
| Precision | 0.9533 | 0.8966 |
| Recall | 0.8288 | 0.7800 |
| **F1-score** | **0.8857** | **0.8342** |

**Melhor configuração:** 1 camada escondida com 20 neurônios · lr 0.5 · mini-batch 32 · GELU · Dropout 0.3 · Early stopping (paciência 10)

---

## Estrutura do projeto

```
├── src/
│   ├── geracao_amostra.py       # Gera a amostra reprodutível do PaySim
│   ├── carregamento.py          # Carregamento dos dados
│   ├── preprocessamento.py      # Pipeline de pré-processamento (sem data leakage)
│   ├── rede_mlp.py              # Definição da arquitetura MLP em PyTorch
│   ├── treinamento.py           # Loop de treino com early stopping
│   ├── experimentos_fatores.py  # Experimento fatorial: neurônios × taxa de aprendizado
│   ├── experimentos_gd.py       # Comparação Batch × Mini-batch × Stochastic GD
│   ├── selecionar_melhor.py     # Ranking das configurações
│   ├── modelo_final.py          # Treinamento e avaliação do modelo final
│   └── gerar_graficos.py        # Geração de todos os gráficos
├── resultados/
│   ├── graficos/                # Curvas de treino, boxplots, matriz de confusão
│   ├── experimentos_fatores.csv
│   ├── experimentos_gd.csv
│   ├── modelo_final_metricas.csv
│   └── modelo_final_matriz_confusao.csv
├── RELATORIO.md                 # Relatório completo com análise dos experimentos
├── requirements.txt
└── README.md
```

---

## Metodologia

- **Pré-processamento em pipeline** (scikit-learn): imputação, one-hot encoding, normalização — sem vazamento de dados entre treino e validação.
- **Validação cruzada estratificada** com 5 folds + 10 sementes distintas por configuração.
- **Experimento fatorial** variando neurônios (5, 10, 20) × taxa de aprendizado (0.001 → 0.5).
- **Comparação de estratégias de gradiente descendente:** Batch, Mini-batch 32, Mini-batch 64 e Stochastic GD.
- **Early stopping** (paciência 10) com restauração dos pesos da melhor época.

---

## Stack

- Python 3
- PyTorch — implementação da rede MLP
- scikit-learn — pipeline de pré-processamento e validação cruzada
- pandas / numpy — manipulação de dados
- matplotlib / seaborn — visualizações

---

## Como reproduzir

```bash
pip install -r requirements.txt

python src/geracao_amostra.py

python src/experimentos_fatores.py
python src/experimentos_gd.py

python src/selecionar_melhor.py
python src/modelo_final.py

python src/gerar_graficos.py
```

> O dataset PaySim original deve ser baixado separadamente no [Kaggle](https://www.kaggle.com/datasets/ealaxi/paysim1) e colocado em `dados/paysim.csv`.

---

## Relatório

O relatório completo está em [`RELATORIO.md`](RELATORIO.md) e inclui justificativas de arquitetura, análise de overfitting, efeito do dropout e do early stopping, e comparação detalhada entre as estratégias de gradiente descendente.
