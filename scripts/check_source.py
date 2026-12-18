"""Check Python syntax and verify the files pinned by the experiment manifest."""

import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check_syntax(root: Path) -> tuple[int, list[str]]:
    """Parse the project's Python files without importing optional dependencies."""
    files = list(root.glob("*.py"))
    for folder in ("offline_rl", "scripts", "tests"):
        files.extend((root / folder).rglob("*.py"))

    errors = []
    for path in sorted(files):
        name = path.relative_to(root).as_posix()
        try:
            ast.parse(path.read_bytes(), filename=name)
        except (SyntaxError, ValueError) as exc:
            errors.append(f"Invalid Python in {name}: {exc}")
    return len(files), errors


def check_manifest(root: Path, manifest: dict) -> list[str]:
    """Compare packaged files with the archived checksums, including the fixture."""
    errors = []
    for row in manifest["files"]:
        name = row["destination"]
        path = root / name
        if not path.is_file():
            errors.append(f"Missing: {name}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["packaged_sha256"]:
            errors.append(f"Changed: {name}")
        if not name.startswith("tests/") and digest != row["source_sha256"]:
            errors.append(f"Production source differs from original: {name}")

    fixture = manifest["fixture"]
    path = root / fixture["path"]
    if not path.is_file():
        errors.append(f"Missing: {fixture['path']}")
    elif hashlib.sha256(path.read_bytes()).hexdigest() != fixture["sha256"]:
        errors.append("Historical test fixture changed")
    return errors


def main() -> None:
    manifest = json.loads((ROOT / "docs/source_manifest.json").read_text(encoding="utf-8"))
    count, errors = check_syntax(ROOT)
    errors.extend(check_manifest(ROOT, manifest))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Parsed {count} Python files.")
    print(f"Validated {len(manifest['files'])} source/test files and historical fixture.")


if __name__ == "__main__":
    main()
