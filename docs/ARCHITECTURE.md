# Arquitetura do Projeto

## Visão Geral

Este documento descreve a arquitetura e design do projeto de Análise de Sentimentos de Reviews do Yelp.

## Estrutura de Módulos

### 1. `data_loader.py`

**Responsabilidade:** Carregamento e preparação inicial dos dados

**Principais Funções:**

- `download_yelp_dataset()`: Download via Kaggle Hub
- `load_reviews()`: Leitura do JSON
- `classify_sentiment()`: Classificação inicial baseada em estrelas
- `prepare_dataset()`: Pipeline completo de preparação

**Dependências:**

- pandas
- numpy
- kagglehub

---

### 2. `preprocessing.py`

**Responsabilidade:** Limpeza e processamento de texto

**Pipeline de Processamento:**

1. Conversão para minúsculas
2. Remoção de números
3. Remoção de stopwords
4. Remoção de pontuação
5. Lematização

**Principais Funções:**

- `clean_text()`: Pipeline completa
- `preprocess_dataframe()`: Aplica em DataFrame
- `get_vocabulary_stats()`: Estatísticas do corpus

**Dependências:**

- nltk
- spacy
- pandas

---

### 3. `visualization.py`

**Responsabilidade:** Criação de gráficos e visualizações

**Tipos de Visualizações:**

- Distribuição de estrelas
- Distribuição de sentimentos
- Word clouds
- Matrizes de confusão
- Curvas ROC
- Comparação de modelos

**Principais Funções:**

- `plot_stars_distribution()`
- `plot_sentiment_distribution()`
- `plot_wordclouds_by_sentiment()`
- `plot_confusion_matrix()`
- `plot_roc_curves()`
- `plot_model_comparison()`

**Dependências:**

- matplotlib
- seaborn
- wordcloud

---

### 4. `models.py`

**Responsabilidade:** Treinamento e avaliação de modelos ML

**Classe Principal:** `SentimentClassifier`

**Modelos Implementados:**

- Naive Bayes (MultinomialNB)
- SVM (LinearSVC)
- Regressão Logística

**Pipeline de ML:**

1. Divisão treino/teste
2. Vetorização TF-IDF
3. Treinamento
4. Predição
5. Avaliação

**Métricas:**

- Acurácia
- F1-Score
- Precisão
- Recall
- Matriz de Confusão

**Dependências:**

- scikit-learn
- numpy
- pandas

---

### 5. `utils.py`

**Responsabilidade:** Funções auxiliares e configurações

**Principais Funções:**

- `setup_environment()`: Configuração inicial
- `create_project_dirs()`: Criação de diretórios
- `save_results()`: Persistência de resultados
- `load_spacy_model()`: Carregamento do spaCy

---

### 6. `main.py`

**Responsabilidade:** Orquestração do pipeline completo

**Fluxo de Execução:**

1. Parse de argumentos
2. Setup do ambiente
3. Carregamento de dados
4. Visualizações exploratórias
5. Pré-processamento
6. Treinamento de modelos
7. Avaliação e comparação
8. Salvamento de resultados

---

## Fluxo de Dados

```
Dataset (JSON)
    ↓
data_loader.py → DataFrame bruto
    ↓
preprocessing.py → DataFrame limpo
    ↓
models.py → Vetorização TF-IDF
    ↓
models.py → Treinamento ML
    ↓
models.py → Avaliação
    ↓
visualization.py → Gráficos
    ↓
Resultados (CSV, PNG)
```

---

## Decisões de Design

### Modularização

O código foi modularizado para:

- Facilitar manutenção
- Permitir reutilização
- Melhorar testabilidade
- Clareza de responsabilidades

### Vetorização TF-IDF

Escolhida por:

- Boa performance em classificação de texto
- Ponderação de termos frequentes
- Redução de dimensionalidade
- Compatibilidade com scikit-learn

### Modelos Escolhidos

**Naive Bayes:**

- Baseline rápido
- Bom para texto
- Interpretável

**SVM:**

- Alta acurácia
- Bom com alta dimensionalidade
- Robusto

**Regressão Logística:**

- Interpretável
- Probabilidades calibradas
- Referência sólida

---

## Extensibilidade

O projeto pode ser estendido:

1. **Novos Modelos:**

   - Adicionar em `models.py`
   - Implementar interface similar

2. **Novos Pré-processamentos:**

   - Adicionar funções em `preprocessing.py`
   - Integrar no pipeline `clean_text()`

3. **Novas Visualizações:**

   - Adicionar em `visualization.py`
   - Chamar em `main.py`

4. **Novos Datasets:**
   - Adaptar `data_loader.py`
   - Manter interface de DataFrame

---

## Considerações de Performance

- **Limitação de Dados:** `num_rows` para controlar memória
- **TF-IDF:** `max_features` para dimensionalidade
- **Processamento:** spaCy é eficiente mas pode ser lento
- **Alternativa:** Desabilitar lematização para velocidade

---

## Requisitos de Sistema

- **RAM:** Mínimo 4GB (recomendado 8GB)
- **Disco:** ~2GB para dataset completo
- **CPU:** Qualquer processador moderno
- **GPU:** Não necessária

---

**Data:** Novembro 2025
