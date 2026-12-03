"""Apply the upstream YAML guard to the production source trees owned by CiteMem."""

import json
from pathlib import Path
import runpy
import tempfile

from _bootstrap import ROOT


def main():
    checker = ROOT.parent / "Code/scripts/check_model_yaml.py"
    scan = runpy.run_path(str(checker))["scan"]
    with tempfile.TemporaryDirectory(dir=ROOT) as stage:
        mirror = Path(stage) / "Code"
        for name in ("src", "scripts", "plugins"):
            for path in (ROOT / name).rglob("*"):
                if path.is_file() and path.suffix in {".py", ".sh", ".sbatch"}:
                    target = mirror / path.relative_to(ROOT)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.symlink_to(path)
        result = scan(Path(stage))
    print(json.dumps(result, indent=2))
    return 0 if result["files_scanned"] and result["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
