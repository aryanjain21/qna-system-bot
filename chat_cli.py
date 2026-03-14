"""
Interactive command-line chat interface for the Q&A bot.

Lets you ask questions directly without starting the HTTP API server.
Useful for quick testing during development.

Usage:
    python chat_cli.py
"""
import sys

from rag import answer_question

BANNER = """
╔══════════════════════════════════════════════════════════╗
║            RAG Q&A Support Bot  —  CLI Mode              ║
║                                                          ║
║  Ask questions about the crawled knowledge base.         ║
║  Type  'exit'  or  'quit'  (or press Ctrl+C) to stop.   ║
╚══════════════════════════════════════════════════════════╝
"""

DIVIDER = "─" * 62


def main() -> None:
    print(BANNER)

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            sys.exit(0)

        if question.lower() in {"exit", "quit", "q", "bye", ":q"}:
            print("Goodbye!")
            break

        if not question:
            continue

        print()  # breathing room before answer

        try:
            result = answer_question(question)
        except Exception as exc:
            print(f"[Error] {exc}\n")
            continue

        # ── Print answer ──────────────────────────────────────────────────
        print(f"Bot: {result['answer']}")

        # ── Print sources ─────────────────────────────────────────────────
        if result["sources"]:
            print("\nSources:")
            for i, src in enumerate(result["sources"], 1):
                title = src.get("title", src["url"])
                print(f"  [{i}] {title}")
                print(f"       {src['url']}")

        print(f"\n[{result['chunks_used']} context chunk(s) used]")
        print(DIVIDER + "\n")


if __name__ == "__main__":
    main()
