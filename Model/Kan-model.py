"""CLI entry point: python Model/Kan-model.py train|test --help."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from Model.kan_model import KANRanker, main

if __name__ == "__main__":
    main()
