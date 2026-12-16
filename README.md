# Ingestão e Busca Semântica com LangChain e Postgres

Aplicação de linha de comando que lê um arquivo PDF, armazena seus trechos como vetores no PostgreSQL com pgVector e responde perguntas usando apenas o conteúdo do documento.

- **Ingestão:** `PyPDFLoader` → chunks de 1000 caracteres com overlap de 150 → embeddings da OpenAI → pgVector.
- **Busca:** recupera os 10 trechos mais relevantes (`k=10`), monta o prompt com o contexto e consulta o modelo `gpt-6-luna`.
- **Fora do contexto:** o modelo deve responder exatamente `Não tenho informações necessárias para responder sua pergunta.`

## Tecnologias

- Python 3.11 ou superior (testado com Python 3.13)
- LangChain
- OpenAI (`text-embedding-3-small` para embeddings e `gpt-6-luna` como LLM)
- PostgreSQL 17 + pgVector
- Docker e Docker Compose

## Estrutura do projeto

```text
├── docker-compose.yml
├── requirements.txt
├── .env.example
├── src/
│   ├── config.py         # Carrega e valida as variáveis de ambiente
│   ├── ingest.py         # Lê o PDF e grava os vetores no pgVector
│   ├── search.py         # Busca vetorial, prompt e chamada à LLM
│   └── chat.py           # CLI interativa
├── document.pdf
└── README.md
```

## Configuração

### 1. Ambiente virtual e dependências

Confirme que o Python usado é 3.11 ou superior:

```bash
python3 --version
```

Se necessário, use um interpretador específico, como `python3.13`:

```bash
python3.13 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

### 2. Variáveis de ambiente

Crie o `.env` a partir do template e preencha a chave da OpenAI:

```bash
cp .env.example .env
```

| Variável | Descrição |
| --- | --- |
| `OPENAI_API_KEY` | Chave da API da OpenAI. Obrigatória. |
| `OPENAI_EMBEDDING_MODEL` | Modelo de embeddings. Padrão: `text-embedding-3-small`. |
| `OPENAI_LLM_MODEL` | Modelo de linguagem. Padrão: `gpt-6-luna`. |
| `POSTGRES_PORT` | Porta do PostgreSQL exposta na máquina. Padrão: `5432`. |
| `DATABASE_URL` | URL SQLAlchemy usada pela aplicação. |
| `PG_VECTOR_COLLECTION_NAME` | Nome da collection no pgVector. Padrão: `document_chunks`. |
| `PDF_PATH` | Caminho do PDF relativo à raiz do projeto ou absoluto. Padrão: `document.pdf`. |

O `.env` está no `.gitignore` e não deve ser versionado.

Se a porta `5432` já estiver em uso, altere `POSTGRES_PORT` e a porta correspondente em `DATABASE_URL`. Exemplo:

```dotenv
POSTGRES_PORT=5433
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5433/rag
```

### 3. Banco de dados

Com o Docker em execução, suba o PostgreSQL e o serviço que cria a extensão `vector`:

```bash
docker compose up -d
```

O Compose usa as credenciais de desenvolvimento `postgres` / `postgres` e o banco `rag`. Os dados ficam no volume `postgres_data`.

## Execução

A ordem recomendada é:

```bash
docker compose up -d
python src/ingest.py
python src/chat.py
```

### Ingestão

```bash
python src/ingest.py
```

O script:

1. Carrega o PDF configurado em `PDF_PATH`.
2. Divide o texto em chunks de 1000 caracteres com overlap de 150.
3. Gera os embeddings com o modelo configurado.
4. Recria a collection configurada e grava os novos vetores e metadados.

Cada execução **substitui** o conteúdo anterior da collection, evitando chunks duplicados. Se a ingestão for interrompida antes de terminar, corrija o problema e execute novamente.

### Chat

```bash
python src/chat.py
```

Exemplo:

```text
Chat iniciado. Digite 'sair' para encerrar.

Faça sua pergunta: Qual o faturamento da Empresa SuperTechIABrazil?
PERGUNTA: Qual o faturamento da Empresa SuperTechIABrazil?
RESPOSTA: O faturamento da SuperTechIABrazil é R$ 10.000.000,00.

Faça sua pergunta: Quantos clientes temos em 2024?
PERGUNTA: Quantos clientes temos em 2024?
RESPOSTA: Não tenho informações necessárias para responder sua pergunta.
```

Cada pergunta é independente e utiliza somente os trechos recuperados do PDF. Não há histórico de conversa. Para encerrar, digite `sair`, `exit`, `quit` ou pressione `Ctrl+D` / `Ctrl+C`.

### Consulta avulsa

O `search.py` também pode responder uma única pergunta:

```bash
python src/search.py "Qual o faturamento da Empresa SuperTechIABrazil?"
```

Sem argumentos, o script solicita uma pergunta pelo terminal.

## Como a resposta é gerada

1. A pergunta é vetorizada com o mesmo modelo de embeddings da ingestão.
2. `similarity_search_with_score(pergunta, k=10)` recupera os 10 trechos mais relevantes.
3. Os conteúdos dos trechos são concatenados e inseridos no `PROMPT_TEMPLATE` de `src/search.py`.
4. O prompt é enviado ao modelo configurado em `OPENAI_LLM_MODEL`.
5. A resposta é exibida no terminal.

Não há filtro por score de similaridade: os 10 resultados são enviados ao modelo, e as regras do prompt determinam quando a resposta deve ser a frase padrão de ausência de informação. O `gpt-6-luna` não aceita `temperature=0`; por isso a aplicação não define esse parâmetro.

## Troca de modelos

- **Modelo de linguagem:** altere `OPENAI_LLM_MODEL`. Não é necessário refazer a ingestão.
- **Modelo de embeddings:** altere `OPENAI_EMBEDDING_MODEL` e execute `python src/ingest.py` novamente. A ingestão recria a collection com a nova dimensão de vetor. Se a busca usar um modelo de embedding diferente do utilizado na ingestão, a consulta falhará por incompatibilidade de dimensão.

## Solução de problemas

- **Porta 5432 já alocada:** ajuste `POSTGRES_PORT` e `DATABASE_URL` conforme mostrado acima e execute `docker compose up -d` novamente.
- **Erro de conexão com o banco:** confirme `docker compose ps` e se a porta em `DATABASE_URL` é a mesma de `POSTGRES_PORT`.
- **Collection vazia ou inexistente:** execute `python src/ingest.py`.
- **Incompatibilidade de dimensão na busca:** a collection foi gerada com outro modelo de embeddings; execute a ingestão novamente.
- **Erro da OpenAI:** confirme `OPENAI_API_KEY`, o acesso aos modelos configurados e a conexão com a internet.
- **PDF sem texto:** o `PyPDFLoader` não faz OCR; o PDF precisa ter texto selecionável.
