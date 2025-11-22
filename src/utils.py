"""
Módulo de utilidades.

Contém funções auxiliares para download de recursos, configurações e outras operações.
"""

import nltk
import warnings
from pathlib import Path


def setup_environment() -> None:
    """
    Configura o ambiente, fazendo download de recursos necessários e configurações.
    """
    print("Configurando ambiente...")
    
    # Suprime warnings desnecessários
    warnings.filterwarnings("ignore")
    
    # Download de recursos do NLTK
    try:
        print("Baixando recursos do NLTK...")
        nltk.download('punkt', quiet=True)
        nltk.download('punkt_tab', quiet=True)
        nltk.download('stopwords', quiet=True)
        print("Recursos do NLTK baixados com sucesso!")
    except Exception as e:
        print(f"Erro ao baixar recursos do NLTK: {e}")
    
    print("Ambiente configurado!\n")


def create_project_dirs() -> None:
    """
    Cria a estrutura de diretórios do projeto.
    """
    dirs = ['data', 'models', 'results', 'visualizations']
    
    for dir_name in dirs:
        Path(dir_name).mkdir(exist_ok=True)
    
    print("Estrutura de diretórios criada!")


def save_results(results_df, filename: str = 'results/model_comparison.csv') -> None:
    """
    Salva os resultados em um arquivo CSV.
    
    Args:
        results_df: DataFrame com resultados
        filename: Nome do arquivo para salvar
    """
    results_df.to_csv(filename, index=False)
    print(f"Resultados salvos em: {filename}")


def load_spacy_model(model_name: str = 'en_core_web_sm') -> any:
    """
    Carrega o modelo spaCy, fazendo download se necessário.
    
    NOTA: Não funciona com Python 3.14+ devido a incompatibilidades.
    
    Args:
        model_name: Nome do modelo spaCy
        
    Returns:
        Modelo spaCy carregado ou None se não disponível
    """
    try:
        import spacy
        import sys
        
        # Verifica versão do Python
        if sys.version_info >= (3, 13):
            print("⚠️  Python 3.13+ detectado. spaCy pode não ser compatível.")
            print("    A lemmatização será desabilitada automaticamente.")
            return None
            
        nlp = spacy.load(model_name)
        print(f"Modelo spaCy '{model_name}' carregado!")
        return nlp
    except OSError:
        print(f"Modelo '{model_name}' não encontrado. Fazendo download...")
        import subprocess
        subprocess.run(['python', '-m', 'spacy', 'download', model_name])
        import spacy
        nlp = spacy.load(model_name)
        print(f"Modelo spaCy '{model_name}' carregado!")
        return nlp
    except ImportError:
        print("⚠️  spaCy não instalado. Lemmatização desabilitada.")
        return None


def print_section(title: str, width: int = 60) -> None:
    """
    Imprime um título de seção formatado.
    
    Args:
        title: Título da seção
        width: Largura da linha
    """
    print(f"\n{'='*width}")
    print(f"{title.center(width)}")
    print(f"{'='*width}\n")


def format_time(seconds: float) -> str:
    """
    Formata tempo em segundos para string legível.
    
    Args:
        seconds: Tempo em segundos
        
    Returns:
        str: Tempo formatado
    """
    mins, secs = divmod(int(seconds), 60)
    hours, mins = divmod(mins, 60)
    
    if hours > 0:
        return f"{hours}h {mins}m {secs}s"
    elif mins > 0:
        return f"{mins}m {secs}s"
    else:
        return f"{secs}s"
