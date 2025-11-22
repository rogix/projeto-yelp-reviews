"""
Módulo de modelos de Machine Learning.

Este módulo contém classes e funções para treinamento e avaliação de modelos
de classificação de sentimentos, incluindo Naive Bayes, SVM e Regressão Logística.
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report,
    f1_score, roc_auc_score, roc_curve
)
from sklearn.preprocessing import label_binarize
from typing import Tuple, Dict, Any


class SentimentClassifier:
    """
    Classe base para classificação de sentimentos.
    
    Encapsula todo o pipeline de vetorização, treinamento e avaliação de modelos.
    """
    
    def __init__(self, model_type: str = 'naive_bayes'):
        """
        Inicializa o classificador.
        
        Args:
            model_type: Tipo do modelo ('naive_bayes', 'svm', ou 'logistic_regression')
        """
        self.model_type = model_type
        self.model = None
        self.vectorizer = None
        self.sentiment_map = {'negative': 0, 'regular': 1, 'positive': 2}
        
        # Inicializa o modelo específico
        self._init_model()
    
    def _init_model(self):
        """Inicializa o modelo de ML baseado no tipo escolhido."""
        if self.model_type == 'naive_bayes':
            self.model = MultinomialNB()
        elif self.model_type == 'svm':
            self.model = LinearSVC(max_iter=5000, random_state=42)
        elif self.model_type == 'logistic_regression':
            self.model = LogisticRegression(max_iter=1000, random_state=42)
        else:
            raise ValueError(f"Tipo de modelo inválido: {self.model_type}")
    
    def prepare_data(self, df: pd.DataFrame, text_column: str = 'clean_text',
                    test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Prepara os dados para treinamento e teste.
        
        Args:
            df: DataFrame com textos e sentimentos
            text_column: Nome da coluna com texto processado
            test_size: Proporção dos dados para teste
            random_state: Seed para reprodutibilidade
            
        Returns:
            Tuple: (X_train, X_test, y_train, y_test)
        """
        # Converte sentimentos para valores numéricos
        y = df['sentiment'].map(self.sentiment_map)
        X = df[text_column]
        
        # Divide em treino e teste
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"Dados divididos: {len(X_train)} treino, {len(X_test)} teste")
        
        return X_train, X_test, y_train, y_test
    
    def vectorize_text(self, X_train: pd.Series, X_test: pd.Series,
                      max_features: int = 5000) -> Tuple:
        """
        Vetoriza os textos usando TF-IDF.
        
        Args:
            X_train: Textos de treino
            X_test: Textos de teste
            max_features: Número máximo de features TF-IDF
            
        Returns:
            Tuple: (X_train_tfidf, X_test_tfidf)
        """
        print(f"Vetorizando textos com TF-IDF (max_features={max_features})...")
        
        self.vectorizer = TfidfVectorizer(max_features=max_features)
        X_train_tfidf = self.vectorizer.fit_transform(X_train)
        X_test_tfidf = self.vectorizer.transform(X_test)
        
        print(f"Shape da matriz TF-IDF: {X_train_tfidf.shape}")
        
        return X_train_tfidf, X_test_tfidf
    
    def train(self, X_train_tfidf, y_train) -> None:
        """
        Treina o modelo.
        
        Args:
            X_train_tfidf: Matriz TF-IDF de treino
            y_train: Labels de treino
        """
        print(f"Treinando modelo {self.model_type}...")
        self.model.fit(X_train_tfidf, y_train)
        print("Modelo treinado com sucesso!")
    
    def predict(self, X_test_tfidf) -> np.ndarray:
        """
        Faz predições usando o modelo treinado.
        
        Args:
            X_test_tfidf: Matriz TF-IDF de teste
            
        Returns:
            np.ndarray: Predições do modelo
        """
        return self.model.predict(X_test_tfidf)
    
    def evaluate(self, y_test, y_pred) -> Dict[str, Any]:
        """
        Avalia o desempenho do modelo.
        
        Args:
            y_test: Labels reais de teste
            y_pred: Predições do modelo
            
        Returns:
            Dict: Dicionário com métricas de avaliação
        """
        # Calcula métricas
        accuracy = accuracy_score(y_test, y_pred) * 100
        f1 = f1_score(y_test, y_pred, average='weighted')
        cm = confusion_matrix(y_test, y_pred)
        
        # Mapeia de volta para nomes de sentimentos
        sentiment_names = ['negative', 'regular', 'positive']
        report = classification_report(y_test, y_pred, 
                                      target_names=sentiment_names,
                                      output_dict=True)
        
        results = {
            'accuracy': round(accuracy, 2),
            'f1_score': round(f1, 4),
            'confusion_matrix': cm,
            'classification_report': report
        }
        
        # Imprime resultados
        print(f"\n{'='*50}")
        print(f"Resultados do modelo: {self.model_type}")
        print(f"{'='*50}")
        print(f"Acurácia: {results['accuracy']}%")
        print(f"F1-Score: {results['f1_score']}")
        print(f"\nMatriz de Confusão:")
        print(cm)
        print(f"\n{classification_report(y_test, y_pred, target_names=sentiment_names)}")
        
        return results
    
    def cross_validate(self, X_train_tfidf, y_train, cv: int = 5) -> float:
        """
        Realiza validação cruzada do modelo.
        
        Args:
            X_train_tfidf: Matriz TF-IDF de treino
            y_train: Labels de treino
            cv: Número de folds
            
        Returns:
            float: F1-score médio da validação cruzada
        """
        print(f"Realizando validação cruzada ({cv} folds)...")
        scores = cross_val_score(self.model, X_train_tfidf, y_train, 
                                cv=cv, scoring='f1_weighted')
        mean_score = scores.mean()
        print(f"F1-Score médio (CV): {mean_score:.4f}")
        
        return mean_score


def train_all_models(df: pd.DataFrame, text_column: str = 'clean_text') -> pd.DataFrame:
    """
    Treina e avalia todos os modelos disponíveis.
    
    Args:
        df: DataFrame com dados pré-processados
        text_column: Nome da coluna com texto limpo
        
    Returns:
        pd.DataFrame: DataFrame com comparação de resultados
    """
    models = ['naive_bayes', 'svm', 'logistic_regression']
    results = []
    
    for model_type in models:
        print(f"\n{'#'*60}")
        print(f"Treinando modelo: {model_type.upper()}")
        print(f"{'#'*60}\n")
        
        # Cria e treina o classificador
        classifier = SentimentClassifier(model_type=model_type)
        
        # Prepara os dados
        X_train, X_test, y_train, y_test = classifier.prepare_data(df, text_column)
        
        # Vetoriza
        X_train_tfidf, X_test_tfidf = classifier.vectorize_text(X_train, X_test)
        
        # Treina
        classifier.train(X_train_tfidf, y_train)
        
        # Prediz
        y_pred = classifier.predict(X_test_tfidf)
        
        # Avalia
        metrics = classifier.evaluate(y_test, y_pred)
        
        # Armazena resultados
        results.append({
            'Modelo': model_type.replace('_', ' ').title(),
            'Accuracy': metrics['accuracy'],
            'F1-Score': metrics['f1_score']
        })
    
    # Cria DataFrame com resultados
    results_df = pd.DataFrame(results)
    
    print(f"\n{'='*60}")
    print("COMPARAÇÃO FINAL DOS MODELOS")
    print(f"{'='*60}")
    print(results_df.to_string(index=False))
    
    return results_df


def get_feature_importance(classifier: SentimentClassifier, 
                          top_n: int = 20) -> Dict[str, list]:
    """
    Obtém as features mais importantes para cada classe.
    
    Args:
        classifier: Classificador treinado
        top_n: Número de features a retornar
        
    Returns:
        Dict: Dicionário com top features por classe
    """
    if classifier.vectorizer is None:
        raise ValueError("O classificador ainda não foi treinado!")
    
    feature_names = classifier.vectorizer.get_feature_names_out()
    
    if hasattr(classifier.model, 'coef_'):
        # Para modelos lineares (SVM, Logistic Regression)
        coefs = classifier.model.coef_
    elif hasattr(classifier.model, 'feature_log_prob_'):
        # Para Naive Bayes
        coefs = classifier.model.feature_log_prob_
    else:
        return {}
    
    sentiment_names = ['negative', 'regular', 'positive']
    top_features = {}
    
    for i, sentiment in enumerate(sentiment_names):
        top_indices = np.argsort(coefs[i])[-top_n:][::-1]
        top_features[sentiment] = [feature_names[idx] for idx in top_indices]
    
    return top_features
