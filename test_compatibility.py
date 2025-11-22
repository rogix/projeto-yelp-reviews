#!/usr/bin/env python3
"""
Script de verificação de ambiente: garante uso de Python 3.12.x.
Falha explicitamente se versão for diferente de 3.12.
"""

import sys

print(f"Python completo: {sys.version}")
print(f"Versão detectada: {sys.version_info.major}.{sys.version_info.minor}")
print()

if sys.version_info[:2] != (3, 12):
    print("✗ Versão incorreta. Este projeto exige Python 3.12.x")
    print("   Instale com pyenv: pyenv install 3.12.0 && pyenv local 3.12.0")
    sys.exit(1)
else:
    print("✓ Versão correta (3.12.x)")
    print()

# Testa importações básicas
print("Testando importações...")

try:
    import numpy as np
    print("✓ numpy")
except ImportError as e:
    print(f"✗ numpy: {e}")

try:
    import pandas as pd
    print("✓ pandas")
except ImportError as e:
    print(f"✗ pandas: {e}")

try:
    from sklearn.feature_extraction.text import TfidfVectorizer
    print("✓ scikit-learn")
except ImportError as e:
    print(f"✗ scikit-learn: {e}")

try:
    import nltk
    print("✓ nltk")
except ImportError as e:
    print(f"✗ nltk: {e}")

try:
    import matplotlib.pyplot as plt
    print("✓ matplotlib")
except ImportError as e:
    print(f"✗ matplotlib: {e}")

try:
    import kagglehub
    print("✓ kagglehub")
except ImportError as e:
    print(f"✗ kagglehub: {e}")

print()
print("Testando spaCy...")
try:
    import spacy  # noqa: F401
    from spacy.util import is_package
    print("✓ spaCy importado")
    if is_package("en_core_web_sm"):
        try:
            import spacy
            spacy.load("en_core_web_sm")
            print("✓ Modelo en_core_web_sm disponível")
        except Exception as e:
            print(f"✗ Falha ao carregar modelo: {type(e).__name__}")
            print("   Reinstale: python -m spacy download en_core_web_sm")
    else:
        print("✗ Modelo en_core_web_sm não encontrado – execute: python -m spacy download en_core_web_sm")
except Exception as e:
    print(f"✗ spaCy não disponível: {type(e).__name__}")
    print("   Instale: pip install spacy && python -m spacy download en_core_web_sm")

# Testa módulo de preprocessing
print()
print("Testando src/preprocessing.py...")
try:
    from src.preprocessing import SPACY_AVAILABLE, clean_text
    print(f"✓ Módulo importado")
    print(f"  spaCy disponível: {SPACY_AVAILABLE}")
    
    # Testa limpeza de texto
    texto_teste = "This is a TEST! Running 123 tests..."
    texto_limpo = clean_text(texto_teste)
    print(f"  Teste de limpeza:")
    print(f"    Original: {texto_teste}")
    print(f"    Limpo: {texto_limpo}")
except Exception as e:
    print(f"✗ Erro no módulo: {e}")

print()
print("=" * 50)
print("Ambiente validado: Python 3.12 + dependências principais")
print("Se algum item falhou, corrija antes de executar 'python main.py'.")
print("=" * 50)
