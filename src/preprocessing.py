"""
Módulo de pré-processamento de texto.

Este módulo contém funções para limpeza e preparação de textos das reviews,
incluindo remoção de caracteres especiais, stopwords, lematização, etc.
"""

import re
import string
import pandas as pd
from typing import List
from nltk.corpus import stopwords

# Tenta carregar spaCy, mas funciona sem ele se não disponível (Python 3.14+)
try:
    import spacy
    nlp = spacy.load('en_core_web_sm')
    SPACY_AVAILABLE = True
except (ImportError, OSError, Exception):
    # Captura qualquer erro (incluindo Pydantic ConfigError no Python 3.14+)
    nlp = None
    SPACY_AVAILABLE = False
    print("⚠️  spaCy não disponível. Lemmatização será desabilitada.")

# Define as stopwords do inglês
STOP_WORDS = set(stopwords.words('english'))


def to_lowercase(text: str) -> str:
    """
    Converte o texto para minúsculas.
    
    Args:
        text: Texto a ser convertido
        
    Returns:
        str: Texto em minúsculas
    """
    return text.lower()


def remove_numbers(text: str) -> str:
    """
    Remove todos os números do texto.
    
    Args:
        text: Texto a ser processado
        
    Returns:
        str: Texto sem números
    """
    return re.sub(r'\d+', '', text)


def remove_stopwords(text: str) -> str:
    """
    Remove stopwords (palavras comuns sem significado relevante) do texto.
    
    Args:
        text: Texto a ser processado
        
    Returns:
        str: Texto sem stopwords
    """
    words = text.split()
    filtered_words = [word for word in words if word not in STOP_WORDS]
    return ' '.join(filtered_words)


def remove_punctuation(text: str) -> str:
    """
    Remove pontuação do texto.
    
    Args:
        text: Texto a ser processado
        
    Returns:
        str: Texto sem pontuação
    """
    return text.translate(str.maketrans('', '', string.punctuation))


def lemmatize_text(text: str) -> str:
    """
    Realiza a lemmatização do texto usando spaCy.
    
    Lemmatização reduz as palavras à sua forma base (lema).
    Exemplo: "running" -> "run", "better" -> "good"
    
    NOTA: Se spaCy não estiver disponível (Python 3.14+), retorna o texto sem modificação.
    
    Args:
        text: Texto a ser lemmatizado
        
    Returns:
        str: Texto lemmatizado (ou original se spaCy indisponível)
    """
    if not SPACY_AVAILABLE or nlp is None:
        return text  # Retorna texto original se spaCy não disponível
    
    doc = nlp(text)
    lemmatized = [token.lemma_ for token in doc]
    return ' '.join(lemmatized)


def clean_text(text: str, 
               lowercase: bool = True,
               remove_nums: bool = True,
               remove_stops: bool = True,
               remove_punct: bool = True,
               lemmatize: bool = True) -> str:
    """
    Aplica uma pipeline completa de limpeza de texto.
    
    Args:
        text: Texto a ser limpo
        lowercase: Se True, converte para minúsculas
        remove_nums: Se True, remove números
        remove_stops: Se True, remove stopwords
        remove_punct: Se True, remove pontuação
        lemmatize: Se True, aplica lematização
        
    Returns:
        str: Texto limpo e processado
    """
    # Conversão para minúsculas
    if lowercase:
        text = to_lowercase(text)
    
    # Remoção de números
    if remove_nums:
        text = remove_numbers(text)
    
    # Remoção de stopwords
    if remove_stops:
        text = remove_stopwords(text)
    
    # Remoção de pontuação
    if remove_punct:
        text = remove_punctuation(text)
    
    # Lematização
    if lemmatize:
        text = lemmatize_text(text)
    
    return text


def preprocess_dataframe(df: pd.DataFrame, text_column: str = 'text') -> pd.DataFrame:
    """
    Aplica o pré-processamento em um DataFrame inteiro.
    
    Cria uma nova coluna 'clean_text' com o texto processado.
    
    Args:
        df: DataFrame contendo a coluna de texto
        text_column: Nome da coluna com o texto original
        
    Returns:
        pd.DataFrame: DataFrame com coluna adicional 'clean_text'
    """
    print("Iniciando pré-processamento dos textos...")
    
    # Aplica a limpeza em cada texto
    df['clean_text'] = df[text_column].apply(clean_text)
    
    print("Pré-processamento concluído!")
    
    return df


def get_vocabulary_stats(df: pd.DataFrame, text_column: str = 'clean_text') -> dict:
    """
    Calcula estatísticas sobre o vocabulário do corpus.
    
    Args:
        df: DataFrame com textos processados
        text_column: Nome da coluna com texto limpo
        
    Returns:
        dict: Dicionário com estatísticas do vocabulário
    """
    all_words = ' '.join(df[text_column]).split()
    unique_words = set(all_words)
    
    stats = {
        'total_words': len(all_words),
        'unique_words': len(unique_words),
        'avg_words_per_review': len(all_words) / len(df)
    }
    
    return stats
