import sys

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_postgres import PGVector

from config import ConfigError, Settings, load_settings

K = 10
NO_INFO_ANSWER = "Não tenho informações necessárias para responder sua pergunta."

PROMPT_TEMPLATE = """
CONTEXTO:
{contexto}

REGRAS:
- Responda somente com base no CONTEXTO.
- Se a informação não estiver explicitamente no CONTEXTO, responda:
  "Não tenho informações necessárias para responder sua pergunta."
- Nunca invente ou use conhecimento externo.
- Nunca produza opiniões ou interpretações além do que está escrito.

EXEMPLOS DE PERGUNTAS FORA DO CONTEXTO:
Pergunta: "Qual é a capital da França?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Quantos clientes temos em 2024?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

Pergunta: "Você acha isso bom ou ruim?"
Resposta: "Não tenho informações necessárias para responder sua pergunta."

PERGUNTA DO USUÁRIO:
{pergunta}

RESPONDA A "PERGUNTA DO USUÁRIO"
"""


class SearchError(RuntimeError):
    """Erro durante a busca ou geração da resposta."""


class RAGSearch:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or load_settings()

        try:
            embeddings = OpenAIEmbeddings(
                model=self.settings.openai_embedding_model,
                api_key=self.settings.openai_api_key,
            )
            self.vector_store = PGVector(
                embeddings=embeddings,
                collection_name=self.settings.collection_name,
                connection=self.settings.database_url,
                use_jsonb=True,
            )
        except Exception as exc:
            raise SearchError(
                "Não foi possível conectar ao banco vetorial. Verifique se o PostgreSQL "
                "está em execução (docker compose up -d) e se a DATABASE_URL está correta."
            ) from exc

        try:
            # Não definimos temperature: alguns modelos, como o gpt-6-luna,
            # não aceitam temperature=0 e usam a temperatura padrão.
            llm = ChatOpenAI(
                model=self.settings.openai_llm_model,
                api_key=self.settings.openai_api_key,
            )
            prompt = ChatPromptTemplate.from_template(PROMPT_TEMPLATE)
            self.chain = prompt | llm | StrOutputParser()
        except Exception as exc:
            raise SearchError(
                "Não foi possível inicializar o modelo de linguagem. Verifique "
                "OPENAI_API_KEY e OPENAI_LLM_MODEL."
            ) from exc

    def answer(self, question: str) -> str:
        question = question.strip()
        if not question:
            raise SearchError("A pergunta não pode estar vazia.")

        try:
            results = self.vector_store.similarity_search_with_score(question, k=K)
        except Exception as exc:
            raise SearchError(
                "Não foi possível consultar o banco vetorial. Verifique se a ingestão "
                "foi executada com o mesmo modelo de embeddings configurado agora."
            ) from exc

        if not results:
            return NO_INFO_ANSWER

        context = "\n\n---\n\n".join(
            document.page_content for document, _score in results
        )

        try:
            answer = self.chain.invoke(
                {"contexto": context, "pergunta": question}
            ).strip()
        except Exception as exc:
            raise SearchError(
                f"Não foi possível obter resposta do modelo "
                f"'{self.settings.openai_llm_model}'. Verifique a chave da OpenAI, "
                "o acesso ao modelo e a conexão com a internet."
            ) from exc

        return answer or NO_INFO_ANSWER


def search_prompt(question: str, *, search: RAGSearch | None = None) -> str:
    rag = search or RAGSearch()
    return rag.answer(question)


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv

    if args:
        question = " ".join(args).strip()
    else:
        try:
            question = input("Faça sua pergunta: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 1

    if not question:
        print("Erro: a pergunta não pode estar vazia.", file=sys.stderr)
        return 1

    try:
        answer = search_prompt(question)
    except (ConfigError, SearchError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1

    print(f"PERGUNTA: {question}")
    print(f"RESPOSTA: {answer}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
