"""
Script de exemplo mostrando uso básico dos módulos.

Este script demonstra como usar os módulos individualmente
para tarefas específicas.
"""

from src.data_loader import prepare_dataset
from src.preprocessing import clean_text, preprocess_dataframe
from src.models import SentimentClassifier
from src.visualization import plot_sentiment_distribution


def exemplo_carregamento():
    """Exemplo: Carregar dados."""
    print("=" * 60)
    print("EXEMPLO 1: Carregamento de Dados")
    print("=" * 60)
    
    df = prepare_dataset(num_rows=1000)
    print(f"\nDados carregados: {df.shape}")
    print(f"\nPrimeiras linhas:")
    print(df[['text', 'stars', 'sentiment']].head())


def exemplo_preprocessamento():
    """Exemplo: Pré-processar um texto."""
    print("\n" + "=" * 60)
    print("EXEMPLO 2: Pré-processamento de Texto")
    print("=" * 60)
    
    texto_original = "This restaurant is AMAZING!!! The food was delicious and the service was great. I'll definitely come back! 5 stars!!!"
    
    print(f"\nTexto original:")
    print(f"  {texto_original}")
    
    texto_limpo = clean_text(texto_original)
    
    print(f"\nTexto limpo:")
    print(f"  {texto_limpo}")


def exemplo_classificacao():
    """Exemplo: Classificar sentimento de uma review."""
    print("\n" + "=" * 60)
    print("EXEMPLO 3: Classificação de Sentimento")
    print("=" * 60)
    
    # Carrega dados pequenos
    df = prepare_dataset(num_rows=500)
    
    # Pré-processa
    df = preprocess_dataframe(df)
    
    # Cria classificador
    classifier = SentimentClassifier(model_type='svm')
    
    # Prepara dados
    X_train, X_test, y_train, y_test = classifier.prepare_data(df)
    
    # Vetoriza
    X_train_tfidf, X_test_tfidf = classifier.vectorize_text(X_train, X_test)
    
    # Treina
    classifier.train(X_train_tfidf, y_train)
    
    # Prediz
    y_pred = classifier.predict(X_test_tfidf)
    
    # Avalia
    results = classifier.evaluate(y_test, y_pred)
    
    print(f"\nResultados:")
    print(f"  Acurácia: {results['accuracy']}%")
    print(f"  F1-Score: {results['f1_score']}")


def exemplo_visualizacao():
    """Exemplo: Criar visualização."""
    print("\n" + "=" * 60)
    print("EXEMPLO 4: Visualização")
    print("=" * 60)
    
    # Carrega dados
    df = prepare_dataset(num_rows=1000)
    
    # Plota distribuição
    print("\nGerando gráfico de distribuição de sentimentos...")
    plot_sentiment_distribution(df)
    print("Gráfico gerado!")


def exemplo_predicao_nova_review():
    """Exemplo: Predizer sentimento de uma nova review."""
    print("\n" + "=" * 60)
    print("EXEMPLO 5: Predição de Nova Review")
    print("=" * 60)
    
    # Treina um modelo pequeno
    df = prepare_dataset(num_rows=1000)
    df = preprocess_dataframe(df)
    
    classifier = SentimentClassifier(model_type='naive_bayes')
    X_train, X_test, y_train, y_test = classifier.prepare_data(df)
    X_train_tfidf, X_test_tfidf = classifier.vectorize_text(X_train, X_test)
    classifier.train(X_train_tfidf, y_train)
    
    # Nova review
    nova_review = "The food was terrible and the service was horrible. Never coming back!"
    
    # Processa
    review_limpa = clean_text(nova_review)
    
    # Vetoriza
    review_tfidf = classifier.vectorizer.transform([review_limpa])
    
    # Prediz
    predicao = classifier.predict(review_tfidf)[0]
    
    # Mapeia de volta
    sentiment_map_inv = {0: 'negative', 1: 'regular', 2: 'positive'}
    sentimento = sentiment_map_inv[predicao]
    
    print(f"\nReview: {nova_review}")
    print(f"Sentimento predito: {sentimento.upper()}")


if __name__ == "__main__":
    # Descomente os exemplos que deseja executar
    
    exemplo_carregamento()
    exemplo_preprocessamento()
    # exemplo_classificacao()  # Demora mais
    # exemplo_visualizacao()   # Requer display
    # exemplo_predicao_nova_review()  # Demora mais
    
    print("\n" + "=" * 60)
    print("Exemplos concluídos!")
    print("=" * 60)
