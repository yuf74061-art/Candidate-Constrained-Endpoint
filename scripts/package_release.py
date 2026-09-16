"""Build a source-only ZIP from an explicit allowlist; exclude experiment caches."""
from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
import re
import zipfile

ROOT_FILES = {
    "README.md", "README_zh.md", "pyproject.toml", "requirements-tested.txt",
    ".gitignore", ".gitattributes", "CITATION.cff", "LICENSE", "LICENSE.txt",
}
ALLOWED = {
    "src": {".py"}, "tests": {".py"}, "scripts": {".py"},
    "docs": {".md"}, "configs": {".json"},
    "reference_results": {".csv", ".json", ".md"}, ".github": {".yml", ".yaml"},
}
SECRET_PATTERNS = (
    r"-----BEGIN (?:OPENSSH |RSA |EC )?PRIVATE KEY-----",
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
    r"\bgithub_pat_[A-Za-z0-9_]{20,}\b",
    r"\bAKIA[A-Z0-9]{16}\b",
    r"(?i)(?:password|passwd|access_token|api_key)\s*[:=]\s*[\"'][^\"']+[\"']",
    r"[A-Za-z]:[/\\](?:Users|home)[/\\]",
    r"/home/[A-Za-z0-9_-]+/",
)


def release_files(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        relative = path.relative_to(root)
        if "__pycache__" in relative.parts:
            continue
        if len(relative.parts) == 1:
            allowed = path.name in ROOT_FILES
        else:
            allowed = path.suffix in ALLOWED.get(relative.parts[0], set())
        if allowed:
            if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
                raise ValueError(f"Symlink or external file cannot be packaged: {relative}")
            files.append(path)
    return files


def package(root: Path, output: Path) -> tuple[int, str]:
    root = root.resolve()
    output = output.resolve()
    if output.exists():
        raise FileExistsError("Refusing to overwrite an existing release archive")
    files = release_files(root)
    if not files or not (root / "src/cc_egr/ranking.py") in files:
        raise ValueError("Missing implementation")
    for path in files:
        text = path.read_text(encoding="utf-8")
        for pattern in SECRET_PATTERNS:
            if re.search(pattern, text):
                raise ValueError(f"Potential private information in {path.relative_to(root)}")
        if path.stat().st_size > 25_000_000:
            raise ValueError(f"Unexpected large file: {path.relative_to(root)}")
    checksums = "\n".join(
        f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(root).as_posix()}"
        for path in files
    ) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as archive:
        for path in files:
            archive.write(path, "CC-EGR/" + path.relative_to(root).as_posix())
        archive.writestr("CC-EGR/SHA256SUMS.txt", checksums)
    with zipfile.ZipFile(output) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive integrity check failed")
    return len(files), hashlib.sha256(output.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    count, digest = package(Path(__file__).resolve().parents[1], args.output)
    print(f"Packaged {count} files; archive SHA-256 {digest}")


if __name__ == "__main__":
    main()
