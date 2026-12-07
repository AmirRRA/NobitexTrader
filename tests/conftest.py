import sys
from pathlib import Path

# The source modules import each other as top-level modules (from trade import ...).
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
