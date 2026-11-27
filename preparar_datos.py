"""Restaura los CSV comprimidos y comprueba sus hashes."""
import gzip
import hashlib
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import NamedTemporaryFile

ROOT = Path(__file__).resolve().parent / "ampliacion_maximo_viable"
MAIN = ROOT / "resultados"
SENS = ROOT / "sensibilidad_final"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def restore(path, expected):
    if path.is_file():
        if sha256(path) != expected:
            raise ValueError(f"El archivo existente no coincide con el manifiesto: {path}")
        return
    with NamedTemporaryFile(mode="wb", dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
    try:
        with gzip.open(path.with_suffix(".csv.gz"), "rb") as stream, temporary.open("wb") as output:
            copyfileobj(stream, output)
        if sha256(temporary) != expected:
            raise ValueError(f"El archivo comprimido no coincide con el manifiesto: {path.name}")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    manifest = json.loads((MAIN / "manifiesto.json").read_text(encoding="utf-8"))
    for name in ("decisiones.csv", "metricas_articulares.csv"):
        restore(MAIN / name, manifest["tablas"][name]["sha256"])
    metadata = json.loads((SENS / "manifiesto.json").read_text(encoding="utf-8"))
    restore(SENS / "decisiones.csv", metadata["sha256"]["decisiones.csv"])
    for name in ("resumen.csv", "contrastes.csv"):
        if sha256(SENS / name) != metadata["sha256"][name]:
            raise ValueError(f"La tabla de sensibilidad no coincide con su manifiesto: {name}")
    print("Tres CSV restaurados y verificados. Tablas de sensibilidad verificadas.")


if __name__ == "__main__":
    main()
