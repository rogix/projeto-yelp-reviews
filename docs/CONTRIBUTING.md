# Guia de Contribuição

## Como Contribuir

Este projeto foi desenvolvido como trabalho acadêmico, mas contribuições são bem-vindas para melhorias e aprendizado.

## Padrões de Código

### Python

Seguimos as convenções PEP 8:

- **Indentação:** 4 espaços
- **Comprimento de linha:** Máximo 88 caracteres (compatível com Black)
- **Docstrings:** Google style
- **Type hints:** Sempre que possível

### Exemplo de Docstring

```python
def process_text(text: str, lowercase: bool = True) -> str:
    """
    Processa um texto aplicando transformações.

    Args:
        text: Texto a ser processado
        lowercase: Se True, converte para minúsculas

    Returns:
        str: Texto processado

    Raises:
        ValueError: Se text estiver vazio
    """
    pass
```

## Estrutura de Commits

### Formato

```
tipo(escopo): descrição breve

Descrição detalhada (opcional)
```

### Tipos

- `feat`: Nova funcionalidade
- `fix`: Correção de bug
- `docs`: Documentação
- `style`: Formatação
- `refactor`: Refatoração
- `test`: Testes
- `chore`: Manutenção

### Exemplos

```
feat(models): adiciona modelo BERT para classificação

fix(preprocessing): corrige remoção de stopwords

docs(readme): atualiza instruções de instalação
```

## Processo de Desenvolvimento

1. **Fork** do repositório
2. Crie uma **branch** (`git checkout -b feature/nova-funcionalidade`)
3. **Commit** suas mudanças (`git commit -m 'feat: adiciona nova funcionalidade'`)
4. **Push** para a branch (`git push origin feature/nova-funcionalidade`)
5. Abra um **Pull Request**

## Testes

Antes de submeter, certifique-se de que:

- [ ] O código roda sem erros
- [ ] As funções têm docstrings
- [ ] Variáveis têm nomes descritivos
- [ ] Não há código comentado desnecessário

## Sugestões de Melhorias

### Funcionalidades

- [ ] Deep Learning (LSTM, BERT)
- [ ] API REST para classificação
- [ ] Dashboard interativo
- [ ] Análise de aspectos
- [ ] Multilíngue

### Otimizações

- [ ] Cache de pré-processamento
- [ ] Paralelização
- [ ] GPU support
- [ ] Modelo compactado

### Documentação

- [ ] Tutoriais em vídeo
- [ ] Mais exemplos
- [ ] FAQ
- [ ] Blog posts

## Contato

Para dúvidas ou sugestões, entre em contato com a equipe do projeto.

---

**Obrigado por contribuir! 🎉**
