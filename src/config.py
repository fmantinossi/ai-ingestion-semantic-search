import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class ConfigError(RuntimeError):
    """Erro de configuração da aplicação."""


@dataclass(frozen=True)
class Settings:
    openai_api_key: str
    openai_embedding_model: str
    openai_llm_model: str
    database_url: str
    collection_name: str
    pdf_path: Path | None


def load_settings(*, require_pdf: bool = False) -> Settings:
    load_dotenv(PROJECT_ROOT / ".env")

    missing: list[str] = []

    def required(name: str) -> str:
        value = os.getenv(name, "").strip()
        if not value:
            missing.append(name)
        return value

    openai_api_key = required("OPENAI_API_KEY")
    openai_embedding_model = required("OPENAI_EMBEDDING_MODEL")
    openai_llm_model = required("OPENAI_LLM_MODEL")
    database_url = required("DATABASE_URL")
    collection_name = required("PG_VECTOR_COLLECTION_NAME")
    pdf_path_value = required("PDF_PATH") if require_pdf else None

    if missing:
        names = ", ".join(missing)
        raise ConfigError(
            f"Variáveis de ambiente obrigatórias ausentes: {names}. "
            "Configure o arquivo .env conforme o .env.example."
        )

    pdf_path: Path | None = None
    if pdf_path_value:
        raw_path = Path(pdf_path_value).expanduser()
        pdf_path = raw_path if raw_path.is_absolute() else PROJECT_ROOT / raw_path

    return Settings(
        openai_api_key=openai_api_key,
        openai_embedding_model=openai_embedding_model,
        openai_llm_model=openai_llm_model,
        database_url=database_url,
        collection_name=collection_name,
        pdf_path=pdf_path,
    )
