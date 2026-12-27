"""Confere data/processed com os hashes de referência da execução verificada.

python scripts/check_output_hashes.py            # compara com reproducibility/
python scripts/check_output_hashes.py --write    # regrava o arquivo de referência
"""

import argparse
import hashlib
import json
from pathlib import Path

from f1_analysis.config.settings import Settings

REFERENCE = Path(__file__).resolve().parents[1] / "reproducibility" / "output_sha256_2026.json"


def output_hashes(processed):
    """SHA-256 dos arquivos de dados; os recibos ficam fora porque registram data e hora."""
    files = sorted(p for p in processed.rglob("*") if p.is_file() and p.suffix != ".json")
    return {
        p.relative_to(processed).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in files
        if "season=2026" in p.as_posix()
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--project-root", type=Path)
    args = parser.parse_args()
    settings = Settings(args.project_root) if args.project_root else Settings()
    current = output_hashes(settings.data_dir / "processed")
    if args.write:
        REFERENCE.parent.mkdir(exist_ok=True)
        text = json.dumps(current, indent=1, sort_keys=True) + "\n"
        REFERENCE.write_text(text, encoding="utf-8", newline="\n")
        print(f"{len(current)} hashes gravados em {REFERENCE.name}")
        return 0
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    missing = sorted(set(expected) - set(current))
    different = sorted(k for k in set(expected) & set(current) if expected[k] != current[k])
    print(f"iguais: {len(expected) - len(missing) - len(different)} de {len(expected)}")
    for label, names in (("ausente", missing), ("diferente", different)):
        for name in names:
            print(f"{label}: {name}")
    return int(bool(missing or different))


if __name__ == "__main__":
    raise SystemExit(main())
