import sys

from langchain_community.document_loaders import PyPDFLoader
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config import ConfigError, load_settings

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


class IngestionError(RuntimeError):
    """Erro durante a ingestão do PDF."""


def ingest_pdf() -> None:
    settings = load_settings(require_pdf=True)
    assert settings.pdf_path is not None

    if not settings.pdf_path.is_file():
        raise IngestionError(f"PDF não encontrado: {settings.pdf_path}")

    try:
        documents = PyPDFLoader(str(settings.pdf_path)).load()
    except Exception as exc:
        raise IngestionError(
            f"Não foi possível ler o PDF: {settings.pdf_path}"
        ) from exc

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = [
        chunk
        for chunk in splitter.split_documents(documents)
        if chunk.page_content.strip()
    ]

    if not chunks:
        raise IngestionError(
            "Nenhum texto foi extraído do PDF. Verifique se ele contém texto selecionável."
        )

    embeddings = OpenAIEmbeddings(
        model=settings.openai_embedding_model,
        api_key=settings.openai_api_key,
    )

    try:
        PGVector.from_documents(
            documents=chunks,
            embedding=embeddings,
            collection_name=settings.collection_name,
            connection=settings.database_url,
            pre_delete_collection=True,
            use_jsonb=True,
        )
    except Exception as exc:
        raise IngestionError(
            "Não foi possível salvar os vetores no banco. Verifique se o PostgreSQL "
            "está em execução (docker compose up -d), a DATABASE_URL e a chave da OpenAI."
        ) from exc

    print(
        f"Ingestão concluída: {len(documents)} página(s), {len(chunks)} chunk(s) "
        f"salvos na collection '{settings.collection_name}'."
    )


def main() -> int:
    try:
        ingest_pdf()
    except (ConfigError, IngestionError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
