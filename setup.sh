#!/bin/bash

# Script de setup rápido do projeto
# Este script automatiza a instalação de todas as dependências

echo "======================================"
echo "  Setup - Projeto Yelp Reviews"
echo "======================================"
echo ""

echo "Checando Python 3.12..."
PY_CMD="$(command -v python3.12 || true)"
if [ -z "$PY_CMD" ]; then
    echo "❌ Python 3.12 não encontrado. Instale antes (pyenv ou brew)."
    echo "   Exemplo: brew install python@3.12"
    exit 1
fi

VER="$($PY_CMD -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"
if [ "$VER" != "3.12" ]; then
    echo "❌ Versão detectada: $VER. O projeto exige exatamente 3.12.x"
    exit 1
fi
echo "✓ Python 3.12 detectado"
echo ""

# Cria ambiente virtual (opcional)
read -p "Criar ambiente virtual (venv)? (s/n) " -n 1 -r
echo ""
if [[ $REPLY =~ ^[Ss]$ ]]; then
    echo "Criando ambiente virtual com Python 3.12..."
    $PY_CMD -m venv venv
    # shellcheck disable=SC1091
    source venv/bin/activate
    echo "✓ venv ativado"
    echo ""
fi

# Instala dependências
echo "Instalando dependências do requirements.txt..."
pip install -r requirements.txt
echo "✓ Dependências instaladas"
echo ""

# Baixa modelo spaCy
echo "Baixando modelo spaCy (en_core_web_sm)..."
$PY_CMD -m spacy download en_core_web_sm || {
    echo "❌ Falha no download do modelo spaCy"; exit 1; }
echo "✓ Modelo spaCy instalado"
echo ""

# Baixa recursos NLTK
echo "Baixando recursos NLTK..."
$PY_CMD -c "import nltk; nltk.download('punkt'); nltk.download('stopwords')"
echo "✓ Recursos NLTK baixados"
echo ""

# Cria diretórios necessários
echo "Criando estrutura de diretórios..."
mkdir -p results visualizations
echo "✓ Diretórios criados"
echo ""

echo "======================================"
echo "  ✓ Setup Concluído!"
echo "======================================"
echo ""
echo "Para executar o projeto:"
echo "  python3 main.py --visualize"
echo ""
echo "Para mais informações:"
echo "  README.md (documentação completa)"
echo "  QUICKSTART.md (guia rápido)"
echo ""
