from functools import lru_cache
from pathlib import Path
from .checkpoint_io import digest, file_sha

ROOT = Path(__file__).resolve().parents[3]
PROJECT = ROOT.parent


def tree_hash(root, pattern="*.py"):
    root = Path(root)
    return digest(
        {
            p.relative_to(root).as_posix(): file_sha(p)
            for p in sorted(root.rglob(pattern))
            if p.is_file() and "__pycache__" not in p.parts
        }
    )


@lru_cache(maxsize=1)
def implementation_hash():
    return tree_hash(ROOT / "src")


def safe_output(path):
    p = Path(path).resolve()
    if ROOT not in p.parents:
        raise ValueError(f"New artifacts must be inside {ROOT}")
    return p


def history_dir(root, cid):
    # Source IDs can contain arbitrary characters; never interpret them as paths.
    return Path(root) / digest(cid)[:24]
