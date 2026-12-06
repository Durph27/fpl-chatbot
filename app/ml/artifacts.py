"""Write local model artifacts atomically."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def save_model_artifact(path, artifact):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        dir=path.parent, mode="w", encoding="utf-8", delete=False
    ) as file:
        temporary_path = Path(file.name)
    try:
        temporary_path.write_text(
            json.dumps(artifact, allow_nan=False), encoding="utf-8"
        )
        temporary_path.replace(path)
    finally:
        temporary_path.unlink(missing_ok=True)
