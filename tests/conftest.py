import sys
from pathlib import Path

TESTS_DIR = Path(__file__).resolve().parent

# The source modules import each other as top-level modules (from trade import ...).
sys.path.insert(0, str(TESTS_DIR.parent / "src"))
# Shared test helpers live in tests/helpers.py and are imported as `from helpers import ...`.
sys.path.insert(0, str(TESTS_DIR))
