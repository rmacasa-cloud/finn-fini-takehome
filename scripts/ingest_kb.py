"""
Ingest the knowledge base into ChromaDB.

Run once before starting the server (or whenever KB files change).
In production this is wired to a CI job that re-ingests on every merge
to the kb/ directory of the content repo.

    python -m scripts.ingest_kb
"""
import logging
import sys

from app.config import config
from app.retriever import KnowledgeBaseRetriever


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    retriever = KnowledgeBaseRetriever()
    count = retriever.ingest_directory(config.kb_path)
    print(f"Ingested {count} chunks from {config.kb_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
