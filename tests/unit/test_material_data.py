import hashlib

from rebco_ai.materials import DATA_DIR


def test_shipped_data_matches_checksums():
    """Every file listed in SHA256SUMS exists and is unmodified; no data file is unlisted."""
    listed = {}
    for line in (DATA_DIR / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split("  ", 1)
        listed[name] = digest
    for name, digest in listed.items():
        assert hashlib.sha256((DATA_DIR / name).read_bytes()).hexdigest() == digest, name
    present = {
        p.relative_to(DATA_DIR).as_posix()
        for p in DATA_DIR.rglob("*")
        if p.is_file() and p.name != "SHA256SUMS" and p.suffix != ".md"
    }
    assert present == set(listed), f"unlisted: {present - set(listed)}, missing: {set(listed) - present}"
