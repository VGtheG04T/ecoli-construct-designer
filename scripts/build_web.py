"""Build the GitHub Pages web bundle in docs/app/.

Copies the exact stdlib baseline code + artefacts the CLI uses, so
the browser (Pyodide) runs identical code and gives identical
predictions. Run after changing core/solubility/hotspots or the
baseline/uncertainty artefacts; tests/test_web.py fails if the
copies drift from the source files.
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILES = [
    "ecoli_construct/__init__.py",
    "ecoli_construct/core.py",
    "ecoli_construct/solubility.py",
    "ecoli_construct/hotspots.py",
    "ecoli_construct/models/solubility_baseline.json",
    "ecoli_construct/models/uncertainty.json",
]


def main() -> None:
    for rel in FILES:
        dest = ROOT / "docs" / "app" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / rel, dest)
        print(f"copied {rel} -> docs/app/{rel}")


if __name__ == "__main__":
    main()
