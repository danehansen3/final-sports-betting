import gzip
import hashlib
from datetime import datetime
from pathlib import Path


class RawStore:
    """Content archive: data/raw/{source}/{endpoint}/{yyyy}/{mm}/{dd}/{HHMMSS}_{sha12}.json.gz"""

    def __init__(self, root: Path):
        self.root = root

    def write(self, source: str, endpoint: str, fetched_at: datetime, body: bytes) -> tuple[str, str]:
        digest = hashlib.sha256(body).hexdigest()
        rel = Path(source, endpoint, fetched_at.strftime("%Y/%m/%d"), f"{fetched_at:%H%M%S%f}_{digest[:12]}.json.gz")
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wb", compresslevel=6) as f:
            f.write(body)
        return str(rel), digest

    def read(self, rel_path: str) -> bytes:
        with gzip.open(self.root / rel_path, "rb") as f:
            return f.read()

    def delete(self, rel_path: str) -> None:
        (self.root / rel_path).unlink(missing_ok=True)
