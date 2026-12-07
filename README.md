# Reasoning Chat — Tree of Thoughts v3

Aplicação acadêmica em Streamlit para demonstrar a estratégia Tree of Thoughts (ToT),
integrada ao Gemini.

## Escopo da versão 3

A implementação atende aos três elementos da Opção C do projeto:

1. **Geração:** o Gemini gera exatamente três caminhos concorrentes e distintos.
2. **Avaliação:** o Gemini avalia explicitamente todos os três caminhos.
3. **Seleção:** o Gemini escolhe um dos caminhos com base nas avaliações e justifica a decisão.
4. **Síntese:** o Gemini formula a resposta final com base no caminho selecionado.

A implementação é independente do domínio do problema. Não contém solver matemático,
regras financeiras, validação de orçamento ou mecanismos especializados.

## Requisitos

- Python 3.10 ou superior
- Chave de API Gemini
- Dependências listadas em `requirements.txt`

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

No Windows (PowerShell), ative o ambiente com:

```powershell
.venv\Scripts\Activate.ps1
```

Configure `GEMINI_API_KEY` no arquivo `.env`.

## Execução

```bash
streamlit run app.py
```

O modelo utilizado está definido em `app.py`:

```python
MODEL = "gemini-3.1-flash-lite"
```

## Testes locais

Os testes simulam as respostas do Gemini e não consomem chamadas da API:

```bash
pytest -q
```

## Estrutura

```text
reasoning_chat_tot_v3/
├── app.py
├── core/
│   ├── __init__.py
│   └── gemini_client.py
├── strategies/
│   ├── __init__.py
│   └── tree_of_thoughts.py
├── tests/
│   └── test_tree_of_thoughts.py
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

## Histórico conversacional

As mensagens são mantidas em `st.session_state` para renderização e são encaminhadas
como contexto textual às etapas de geração, avaliação e síntese do Gemini. O botão
"Nova conversa" limpa o histórico e reinicia o cliente da sessão.

## Fluxo de uma pergunta

Uma execução normal realiza três chamadas ao Gemini:

- uma chamada para geração dos três ramos;
- uma chamada para avaliação dos três ramos e seleção;
- uma chamada para síntese da resposta final.

A aplicação verifica a estrutura das respostas, a presença das três avaliações,
a faixa das notas e se o ramo selecionado existe. Essas verificações são controles
de integridade do fluxo, não um solver ou avaliador especializado do domínio.
