"""Comprueba que cada opción de línea de comandos aparece documentada en el README o en docs/teoria.md.

Lee las llamadas a add_argument de los scripts y busca `--opcion` en los dos documentos. Escribe el
resultado en comparacion/logs/opciones_documentadas.txt. Sale con código 1 si falta alguna.

    python comparacion/comprobar_opciones.py
"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = sorted(ROOT.glob("fase*.py")) + sorted((ROOT / "comparacion").glob("*.py"))
DOCS = [ROOT / "README.md", ROOT / "docs" / "teoria.md"]
OUT = ROOT / "comparacion" / "logs" / "opciones_documentadas.txt"

if __name__ == "__main__":
    docs = {d.name: d.read_text(encoding="utf-8") for d in DOCS}
    lines, missing = ["Opciones de línea de comandos y dónde están documentadas", ""], 0
    for script in SCRIPTS:
        options = re.findall(r"add_argument\(\s*\"(--[a-z0-9-]+)\"", script.read_text(encoding="utf-8"))
        for opt in options:
            pattern = re.compile(re.escape(opt) + r"(?![a-z0-9-])")
            where = [name for name, text in docs.items() if pattern.search(text)]
            missing += not where
            lines.append(f"{script.relative_to(ROOT).as_posix():36s} {opt:18s} {', '.join(where) or 'FALTA'}")
    lines += ["", f"Sin documentar: {missing}"]
    text = "\n".join(lines) + "\n"
    OUT.write_text(text, encoding="utf-8")
    print(text)
    sys.exit(1 if missing else 0)
