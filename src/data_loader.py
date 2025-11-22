"""
Módulo para carregamento e preparação inicial dos dados.

Este módulo contém funções para baixar e carregar o dataset de reviews do Yelp,
incluindo funções auxiliares para manipulação dos dados brutos.
"""

import pandas as pd
import kagglehub
import numpy as np
from typing import Tuple


def download_yelp_dataset() -> str:
    """
    Faz o download do dataset do Yelp via Kaggle Hub.
    
    Returns:
        str: Caminho para o diretório onde o dataset foi baixado
    """
    print("Baixando dataset do Yelp...")
    path = kagglehub.dataset_download("yelp-dataset/yelp-dataset")
    print(f"Dataset baixado em: {path}")
    return path


def load_reviews(dataset_path: str, num_rows: int = 10000) -> pd.DataFrame:
    """
    Carrega o arquivo de reviews do Yelp em formato JSON.
    
    Args:
        dataset_path: Caminho para o diretório contendo o dataset
        num_rows: Número de linhas a carregar (padrão: 10000)
        
    Returns:
        pd.DataFrame: DataFrame com as reviews carregadas
    """
    file_path = f"{dataset_path}/yelp_academic_dataset_review.json"
    print(f"Carregando {num_rows} reviews do arquivo...")
    
    df = pd.read_json(file_path, lines=True, nrows=num_rows)
    print(f"Dataset carregado com sucesso! Shape: {df.shape}")
    
    return df


def classify_sentiment(df: pd.DataFrame) -> pd.DataFrame:
    """
    Classifica o sentimento das reviews baseado no número de estrelas.
    
    Classificação:
    - 1-2 estrelas: negative
    - 3 estrelas: regular
    - 4-5 estrelas: positive
    
    Args:
        df: DataFrame com coluna 'stars'
        
    Returns:
        pd.DataFrame: DataFrame com nova coluna 'sentiment'
    """
    sentiments = ['negative', 'regular', 'positive']
    conditions = [
        (df['stars'] < 3),   # Negativo: 1-2 estrelas
        (df['stars'] == 3),  # Regular: 3 estrelas
        (df['stars'] > 3)    # Positivo: 4-5 estrelas
    ]
    
    df['sentiment'] = np.select(conditions, sentiments, default='unknown')
    
    print("\nDistribuição de sentimentos:")
    print(df['sentiment'].value_counts())
    
    return df


def prepare_dataset(num_rows: int = 10000) -> pd.DataFrame:
    """
    Função principal que orquestra o download, carregamento e classificação dos dados.
    
    Args:
        num_rows: Número de reviews a carregar
        
    Returns:
        pd.DataFrame: DataFrame preparado com sentimentos classificados
    """
    # Download do dataset
    path = download_yelp_dataset()
    
    # Carregamento das reviews
    df = load_reviews(path, num_rows)
    
    # Classificação de sentimentos
    df = classify_sentiment(df)
    
    return df
