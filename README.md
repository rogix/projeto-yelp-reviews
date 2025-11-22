# Projeto Final – Análise de Sentimentos (Yelp Reviews)

Projeto de **PLN + Machine Learning** para classificar reviews do Yelp em três sentimentos: negativo, regular e positivo usando modelos clássicos (Naive Bayes, SVM e Regressão Logística) sobre textos vetorizados com TF‑IDF.

## 🔑 Requisitos

- Python: **3.12 obrigatoriamente** (não use 3.13+/3.14)
- pip atualizado
- Credenciais Kaggle (para download automático do dataset)

Por que 3.12? Garantimos compatibilidade total incluindo lematização via spaCy. Versões posteriores quebram dependências (Pydantic v1 em spaCy).

## ⚙️ Instalação Rápida

```bash
# (Opcional) pyenv para isolar a versão
pyenv install 3.12.0
pyenv local 3.12.0

# Ambiente virtual
python -m venv venv
source venv/bin/activate  # macOS/Linux

# Dependências
pip install -r requirements.txt

# Modelo spaCy
python -m spacy download en_core_web_sm
```

Credenciais Kaggle: coloque `kaggle.json` em `~/.kaggle/`.

## 🚀 Uso Básico

```bash
python main.py                       # pipeline padrão (10k reviews)
python main.py --num_rows 3000       # limita linhas
python main.py --visualize           # gera gráficos
python main.py --models svm          # apenas SVM
python main.py --skip_preprocessing  # reaproveita pré-processado
```

Notebook interativo: `jupyter notebook notebooks/Copy_of_Projeto_Final_Yelp_Reviews.ipynb`

## 📂 Estrutura

```
projeto-final-yelp/
├── main.py
├── requirements.txt
├── README.md
├── src/
│   ├── data_loader.py      # download + preparação
│   ├── preprocessing.py    # limpeza + lematização
│   ├── models.py           # treinamento / avaliação
│   ├── visualization.py    # gráficos e comparações
│   └── utils.py            # utilidades
├── data/                   # dados baixados
├── results/                # métricas e CSV
├── visualizations/         # imagens geradas
└── notebooks/              # análise exploratória
```

## 🔄 Pipeline

1. Download + classificação (estrelas → sentimento)
2. Limpeza: minúsculas, stopwords, pontuação, lematização
3. Vetorização TF‑IDF (até 5.000 features)
4. Treino dos modelos (split 80/20 + validação cruzada)
5. Avaliação e geração de gráficos/resultados

## 📈 Resultados Típicos (10k reviews)

| Modelo              | Acurácia ~ | F1 ~ |
| ------------------- | ---------- | ---- |
| Naive Bayes         | 82%        | 0.78 |
| SVM                 | 84.5%      | 0.82 |
| Regressão Logística | 84%        | 0.81 |

SVM tende a apresentar melhor equilíbrio geral.

## 🛠 Troubleshooting Rápido

| Problema             | Solução                                   |
| -------------------- | ----------------------------------------- |
| Falha `kagglehub`    | `pip install kagglehub`                   |
| spaCy não encontrado | `python -m spacy download en_core_web_sm` |
| Memória              | Reduza `--num_rows`                       |
| Versão Python errada | Garanta `python --version` = 3.12.x       |

## 🔍 Módulos

- `data_loader.py`: download + preparação
- `preprocessing.py`: pipeline de texto (usa spaCy em 3.12)
- `models.py`: treino/comparação de algoritmos
- `visualization.py`: gráficos (distribuições, wordclouds, matrizes)
- `utils.py`: setup e salvamento

## 👥 Equipe

Gabriel Pereira Duarte Junior · Paula Andrea Trillos Milanes · Rebeca Fonseca do Nascimento · Rogerio Marques Pereira · Thiago da Silva do Nascimento

## 🤝 Contribuição

Sugestões e melhorias são bem‑vindas. Padrões: PEP 8, docstrings e type hints. Commits: `feat: ...`, `fix: ...`, `docs: ...`.

## 📚 Referências

Yelp Dataset (Kaggle) · spaCy · scikit-learn · NLTK

## 📝 Licença

Uso educacional – projeto acadêmico.

---

Atualizado: Nov/2025
