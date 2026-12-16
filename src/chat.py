import sys

from config import ConfigError
from search import RAGSearch, SearchError

EXIT_COMMANDS = {"sair", "exit", "quit"}


def main() -> int:
    try:
        search = RAGSearch()
    except (ConfigError, SearchError) as exc:
        print(
            f"Não foi possível iniciar o chat. Verifique os erros de inicialização.\n{exc}",
            file=sys.stderr,
        )
        return 1

    print("Chat iniciado. Digite 'sair' para encerrar.")

    while True:
        try:
            question = input("\nFaça sua pergunta: ").strip()
        except EOFError:
            print("\nEncerrando chat.")
            break
        except KeyboardInterrupt:
            print("\nEncerrando chat.")
            break

        if not question:
            continue

        if question.lower() in EXIT_COMMANDS:
            print("Encerrando chat.")
            break

        print(f"PERGUNTA: {question}")

        try:
            answer = search.answer(question)
        except SearchError as exc:
            print(f"ERRO: {exc}")
            continue
        except KeyboardInterrupt:
            print("\nEncerrando chat.")
            break

        print(f"RESPOSTA: {answer}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
