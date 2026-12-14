"""Train the model and save the artifact + metadata to models/.

Usage:
    python scripts/train.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.model import DEFAULT_MODEL_PATH, save_model, train_model  # noqa: E402


def main() -> None:
    model, metadata = train_model()
    path = save_model(model, metadata)
    print(f"Saved model to {path}")
    print(f"Saved metadata to {path.with_suffix('.json')}")
    print(f"Held-out R2:  {metadata['metrics']['r2']}")
    print(f"Held-out MAE: PKR {metadata['metrics']['mae_pkr']:,.0f}")
    print(f"Artifact path (override with MODEL_PATH): {DEFAULT_MODEL_PATH}")


if __name__ == "__main__":
    main()
