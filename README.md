# Modelos Generativos e Transformers

Atividade 4 da disciplina de **Redes Neurais** – Universidade Estadual do Ceará (UECE).

**Autor:** Francisco Cláudio da Silva Sena Filho

Uso de **modelos pré-treinados** com **Transfer Learning** e **Fine-Tuning** em PyTorch: uma **ResNet-18** treinada no ImageNet é adaptada para classificar **102 espécies de flores** (Oxford Flowers102).

[![Abrir no Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/f-claudiosena/Modelos-Generativos-e-Transformers/blob/main/Atividade4_Transfer_Learning.ipynb)

## Conteúdo

O notebook [`Atividade4_Transfer_Learning.ipynb`](Atividade4_Transfer_Learning.ipynb) já está salvo com todas as saídas e gráficos.

| Etapa | O que é apresentado |
|---|---|
| **Modelo e dataset** | justificativa da escolha da ResNet-18, estrutura da rede, divisão oficial do Flowers102 (treino, validação e teste), pré-processamento e *data augmentation* |
| **Experimento 1 – Extração de características** | backbone congelado (incluindo o Batch Normalization), só a nova camada de saída é treinada |
| **Experimento 2 – Fine-Tuning** | rede inteira descongelada, com taxa de aprendizado menor no backbone do que na nova camada |
| **Controle** | Fine-Tuning com a mesma taxa alta em todas as camadas, para mostrar o efeito da taxa menor |
| **Comparação** | curvas de loss e acurácia, tabela comparativa (parâmetros treináveis, acurácias, losses e tempos), acurácia por classe, matriz de confusão 102×102, confusões mais frequentes, exemplos de acertos e erros com a confiança do modelo |

A melhor época de cada experimento é escolhida **só pela validação**, e o teste é usado uma única vez, no final.

## Resultados principais

| Experimento | Parâmetros treináveis | Melhor época | Acurácia de validação | Acurácia de teste | Tempo de treino (CPU) |
|---|---|---|---|---|---|
| Extração de características | 52.326 (0,47%) | 15 | 83,82% | 81,41% | 27 min |
| Fine-Tuning (backbone 0,0001 / saída 0,001) | 11.228.838 (100%) | 13 | 92,45% | **90,03%** | 43 min |
| Controle (0,001 em todas as camadas) | 11.228.838 (100%) | 7 | 78,82% | 75,56% | 43 min |

## Como executar

**Google Colab:** clique em "Abrir no Colab" e use *Ambiente de execução → Executar tudo*. Com GPU (*Alterar o tipo de ambiente de execução → GPU*) leva poucos minutos; em CPU, cerca de 2 horas. O dataset (~330 MB) e os pesos da ResNet-18 (~45 MB) são baixados automaticamente.

**Localmente:**

```bash
pip install -r requirements.txt
jupyter notebook Atividade4_Transfer_Learning.ipynb
```

As sementes aleatórias são fixas, então os resultados são reproduzíveis no mesmo ambiente.
