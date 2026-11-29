"""Module entrypoint for `python -m rag_agent`."""

from rag_agent.cli import app
from rag_agent.desktop import ensure_windowless_stdio

if __name__ == "__main__":
    ensure_windowless_stdio()
    app()
