"""Verify this package against SHA256SUMS.txt without modifying any data."""

import hashlib
from pathlib import Path


def main():
    root = Path(__file__).resolve().parent
    failures = []
    count = 0
    for line in (root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        expected, relative = line.split("  ", 1)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            failures.append(relative)
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            failures.append(relative)
        count += 1
    if failures:
        raise SystemExit("Checksum mismatch or missing file: " + ", ".join(failures))
    print(f"Verified {count} files.")


if __name__ == "__main__":
    main()
