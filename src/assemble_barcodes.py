"""Join the submitted archive volumes and verify SHA-256 before extracting."""
import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import zipfile


def assemble(directory: Path):
    digest, name = (directory / "barcodes.sha256").read_text(encoding="ascii").split()
    if name != "barcodes.zip":
        raise ValueError("Unexpected archive name")
    dest = directory / name
    files = sorted(directory.glob("barcodes.zip.[0-9][0-9][0-9]"))
    if not files or [p.name for p in files] != [f"{name}.{i:03}" for i in range(1, len(files)+1)]:
        raise ValueError("Missing volume. Download every part into one folder.")
    if dest.exists():
        raise FileExistsError(dest)
    h = sha256()
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp) / name
        with stage.open("wb") as out:
            for volume in files:
                with volume.open("rb") as src:
                    for block in iter(lambda: src.read(2**20), b""):
                        out.write(block)
                        h.update(block)
        if h.hexdigest() != digest:
            raise ValueError("Archive checksum mismatch")
        with zipfile.ZipFile(stage) as z:
            if z.testzip() is not None:
                raise ValueError("Archive CRC error")
        stage.rename(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(assemble(parser.parse_args().directory))
