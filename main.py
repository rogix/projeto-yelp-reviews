"""
Script principal para executar a análise de sentimentos de reviews do Yelp.

Este script orquestra todo o pipeline de análise:
1. Carregamento dos dados
2. Pré-processamento
3. Visualizações
4. Treinamento e avaliação de modelos
5. Comparação de resultados

Uso:
    python main.py --num_rows 10000 --visualize

Autor: Equipe Projeto Final Yelp
Data: Novembro 2025
"""

import argparse
import time
from pathlib import Path

# Importa módulos do projeto
from src.utils import setup_environment, create_project_dirs, save_results, print_section, format_time
from src.data_loader import prepare_dataset
from src.preprocessing import preprocess_dataframe, get_vocabulary_stats
from src.visualization import (
    plot_stars_distribution, 
    plot_sentiment_distribution,
    plot_wordclouds_by_sentiment,
    plot_model_comparison
)
from src.models import train_all_models


def parse_arguments():
    """
    Processa argumentos da linha de comando.
    
    Returns:
        argparse.Namespace: Argumentos parseados
    """
    parser = argparse.ArgumentParser(
        description='Análise de Sentimentos de Reviews do Yelp'
    )
    
    parser.add_argument(
        '--num_rows',
        type=int,
        default=10000,
        help='Número de reviews a carregar (padrão: 10000)'
    )
    
    parser.add_argument(
        '--visualize',
        action='store_true',
        help='Gerar visualizações dos dados'
    )
    
    parser.add_argument(
        '--skip_preprocessing',
        action='store_true',
        help='Pular etapa de pré-processamento (usar dados já processados)'
    )
    
    parser.add_argument(
        '--models',
        nargs='+',
        default=['all'],
        choices=['all', 'naive_bayes', 'svm', 'logistic_regression'],
        help='Modelos a treinar (padrão: all)'
    )
    
    return parser.parse_args()


def main():
    """
    Função principal que executa todo o pipeline de análise.
    """
    # Marca o tempo de início
    start_time = time.time()
    
    # Parse dos argumentos
    args = parse_arguments()
    
    # Configuração inicial
    print_section("ANÁLISE DE SENTIMENTOS - YELP REVIEWS")
    print("Projeto Final - Processamento de Linguagem Natural")
    print("\nMembros da Equipe:")
    print("  - Gabriel Pereira Duarte Junior - 1608450")
    print("  - Paula Andrea Trillos Milanes - 1207333")
    print("  - Rebeca Fonseca do Nascimento - 1497706")
    print("  - Rogerio Marques Pereira - 1469233")
    print("  - Thiago da Silva do Nascimento - 1602032")
    
    # Setup do ambiente
    setup_environment()
    create_project_dirs()
    
    # ========== ETAPA 1: CARREGAMENTO DOS DADOS ==========
    print_section("ETAPA 1: Carregamento dos Dados")
    df = prepare_dataset(num_rows=args.num_rows)
    
    # ========== ETAPA 2: VISUALIZAÇÕES INICIAIS ==========
    if args.visualize:
        print_section("ETAPA 2: Visualizações Exploratórias")
        
        print("Gerando gráfico de distribuição de estrelas...")
        plot_stars_distribution(df, save_path='visualizations/stars_distribution.png')
        
        print("Gerando gráfico de distribuição de sentimentos...")
        plot_sentiment_distribution(df, save_path='visualizations/sentiment_distribution.png')
    
    # ========== ETAPA 3: PRÉ-PROCESSAMENTO ==========
    if not args.skip_preprocessing:
        print_section("ETAPA 3: Pré-processamento dos Textos")
        df = preprocess_dataframe(df)
        
        # Estatísticas do vocabulário
        print("\nEstatísticas do vocabulário:")
        vocab_stats = get_vocabulary_stats(df)
        for key, value in vocab_stats.items():
            print(f"  {key}: {value:.2f}" if isinstance(value, float) else f"  {key}: {value}")
        
        # Visualizações de word clouds
        if args.visualize:
            print("\nGerando word clouds por sentimento...")
            plot_wordclouds_by_sentiment(df)
    
    # ========== ETAPA 4: TREINAMENTO DE MODELOS ==========
    print_section("ETAPA 4: Treinamento e Avaliação de Modelos")
    
    results_df = train_all_models(df, text_column='clean_text')
    
    # Salva resultados
    save_results(results_df, 'results/model_comparison.csv')
    
    # ========== ETAPA 5: COMPARAÇÃO FINAL ==========
    if args.visualize:
        print_section("ETAPA 5: Visualização de Resultados")
        plot_model_comparison(results_df, save_path='visualizations/model_comparison.png')
    
    # ========== CONCLUSÃO ==========
    print_section("ANÁLISE CONCLUÍDA")
    
    # Tempo total de execução
    elapsed_time = time.time() - start_time
    print(f"Tempo total de execução: {format_time(elapsed_time)}")
    
    # Melhor modelo
    best_model_idx = results_df['F1-Score'].idxmax()
    best_model = results_df.loc[best_model_idx]
    
    print(f"\n🏆 Melhor Modelo: {best_model['Modelo']}")
    print(f"   Acurácia: {best_model['Accuracy']}%")
    print(f"   F1-Score: {best_model['F1-Score']}")
    
    print("\nResultados salvos em:")
    print("  - results/model_comparison.csv")
    if args.visualize:
        print("  - visualizations/*.png")
    
    print("\n" + "="*60)


if __name__ == "__main__":
    main()
