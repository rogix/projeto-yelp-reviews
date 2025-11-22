"""
Módulo de visualização de dados.

Este módulo contém funções para criar diferentes tipos de visualizações
dos dados de reviews do Yelp, incluindo distribuições, word clouds, etc.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from wordcloud import WordCloud
from collections import Counter
from typing import List, Dict, Tuple


# Configurações de estilo para os gráficos
plt.style.use('default')
sns.set_palette("husl")


def plot_stars_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plota a distribuição de estrelas nas reviews.
    
    Args:
        df: DataFrame com coluna 'stars'
        save_path: Caminho para salvar o gráfico (opcional)
    """
    stars, counts = np.unique(df['stars'], return_counts=True)
    
    plt.figure(figsize=(10, 6))
    plt.bar(stars, counts, tick_label=['1', '2', '3', '4', '5'], color='steelblue')
    plt.title('Distribuição das Reviews por Estrelas', fontsize=14, fontweight='bold')
    plt.xlabel('Estrelas', fontsize=12)
    plt.ylabel('Número de Reviews', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_sentiment_distribution(df: pd.DataFrame, save_path: str = None) -> None:
    """
    Plota a distribuição de sentimentos (negative, regular, positive).
    
    Args:
        df: DataFrame com coluna 'sentiment'
        save_path: Caminho para salvar o gráfico (opcional)
    """
    plt.figure(figsize=(10, 6))
    df['sentiment'].value_counts().plot(
        kind='bar', 
        color=['red', 'gray', 'green'],
        edgecolor='black'
    )
    plt.title('Distribuição de Sentimentos', fontsize=14, fontweight='bold')
    plt.xlabel('Sentimento', fontsize=12)
    plt.ylabel('Número de Reviews', fontsize=12)
    plt.xticks(rotation=0)
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def create_wordcloud(text: str, title: str = 'Word Cloud', 
                     save_path: str = None) -> None:
    """
    Cria uma nuvem de palavras a partir de um texto.
    
    Args:
        text: Texto para gerar a word cloud
        title: Título do gráfico
        save_path: Caminho para salvar o gráfico (opcional)
    """
    wordcloud = WordCloud(
        width=800, 
        height=400,
        background_color='white',
        colormap='viridis',
        max_words=100
    ).generate(text)
    
    plt.figure(figsize=(12, 6))
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.title(title, fontsize=14, fontweight='bold')
    plt.axis('off')
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_wordclouds_by_sentiment(df: pd.DataFrame, text_column: str = 'clean_text') -> None:
    """
    Cria word clouds separadas para cada sentimento.
    
    Args:
        df: DataFrame com colunas 'sentiment' e texto
        text_column: Nome da coluna contendo o texto limpo
    """
    sentiments = ['negative', 'regular', 'positive']
    colors = ['Reds', 'Greys', 'Greens']
    
    for sentiment, cmap in zip(sentiments, colors):
        # Filtra textos por sentimento
        texts = df[df['sentiment'] == sentiment][text_column]
        combined_text = ' '.join(texts)
        
        # Cria word cloud
        wordcloud = WordCloud(
            width=800, 
            height=400,
            background_color='white',
            colormap=cmap,
            max_words=100
        ).generate(combined_text)
        
        plt.figure(figsize=(12, 6))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.title(f'Palavras Mais Frequentes - Sentimento {sentiment.capitalize()}', 
                 fontsize=14, fontweight='bold')
        plt.axis('off')
        plt.show()


def plot_confusion_matrix(cm: np.ndarray, labels: List[str], 
                         title: str = 'Matriz de Confusão',
                         save_path: str = None) -> None:
    """
    Plota uma matriz de confusão.
    
    Args:
        cm: Matriz de confusão (numpy array)
        labels: Lista de labels das classes
        title: Título do gráfico
        save_path: Caminho para salvar o gráfico (opcional)
    """
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=labels, yticklabels=labels,
                cbar_kws={'label': 'Contagem'})
    plt.title(title, fontsize=14, fontweight='bold')
    plt.ylabel('Classe Real', fontsize=12)
    plt.xlabel('Classe Predita', fontsize=12)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_roc_curves(fpr: Dict, tpr: Dict, roc_auc: Dict, 
                   classes: List[str], title: str = 'Curvas ROC',
                   save_path: str = None) -> None:
    """
    Plota curvas ROC para classificação multiclasse.
    
    Args:
        fpr: Dicionário com false positive rates por classe
        tpr: Dicionário com true positive rates por classe
        roc_auc: Dicionário com AUC scores por classe
        classes: Lista de nomes das classes
        title: Título do gráfico
        save_path: Caminho para salvar o gráfico (opcional)
    """
    plt.figure(figsize=(10, 8))
    colors = ['blue', 'green', 'orange']
    
    for i, (color, class_name) in enumerate(zip(colors, classes)):
        plt.plot(fpr[i], tpr[i], color=color, lw=2,
                label=f'{class_name} (AUC = {roc_auc[class_name]:.2f})')
    
    # Linha diagonal (classificador aleatório)
    plt.plot([0, 1], [0, 1], 'k--', lw=2, label='Aleatório (AUC = 0.50)')
    
    plt.xlabel('Taxa de Falsos Positivos', fontsize=12)
    plt.ylabel('Taxa de Verdadeiros Positivos', fontsize=12)
    plt.title(title, fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_model_comparison(results_df: pd.DataFrame, 
                         save_path: str = None) -> None:
    """
    Plota comparação entre diferentes modelos.
    
    Args:
        results_df: DataFrame com resultados dos modelos
        save_path: Caminho para salvar o gráfico (opcional)
    """
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Gráfico de Accuracy
    axes[0].bar(results_df['Modelo'], results_df['Accuracy'], 
               color=['skyblue', 'lightcoral', 'lightgreen'],
               edgecolor='black')
    axes[0].set_title('Comparação de Acurácia', fontsize=14, fontweight='bold')
    axes[0].set_ylabel('Acurácia (%)', fontsize=12)
    axes[0].set_ylim([0, 100])
    axes[0].grid(axis='y', alpha=0.3)
    
    # Gráfico de F1-Score
    axes[1].bar(results_df['Modelo'], results_df['F1-Score'], 
               color=['skyblue', 'lightcoral', 'lightgreen'],
               edgecolor='black')
    axes[1].set_title('Comparação de F1-Score', fontsize=14, fontweight='bold')
    axes[1].set_ylabel('F1-Score', fontsize=12)
    axes[1].set_ylim([0, 1])
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()


def plot_text_length_distribution(df: pd.DataFrame, text_column: str = 'text',
                                  save_path: str = None) -> None:
    """
    Plota a distribuição do comprimento dos textos.
    
    Args:
        df: DataFrame com coluna de texto
        text_column: Nome da coluna com texto
        save_path: Caminho para salvar o gráfico (opcional)
    """
    df['text_length'] = df[text_column].apply(len)
    
    plt.figure(figsize=(12, 5))
    plt.hist(df['text_length'], bins=50, color='steelblue', edgecolor='black', alpha=0.7)
    plt.title('Distribuição do Comprimento dos Textos', fontsize=14, fontweight='bold')
    plt.xlabel('Número de Caracteres', fontsize=12)
    plt.ylabel('Frequência', fontsize=12)
    plt.grid(axis='y', alpha=0.3)
    
    if save_path:
        plt.savefig(save_path, bbox_inches='tight', dpi=300)
    
    plt.show()
