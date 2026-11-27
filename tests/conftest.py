from pathlib import Path
from uuid import uuid4


def pytest_configure(config):
    # The system pytest temp directory has unrelated restrictive Windows ACLs.
    # Each run gets a fresh workspace-local path; never reset system permissions.
    if not config.option.basetemp:
        root = Path(__file__).resolve().parents[1]
        target = (root / "artifacts/pytest-tmp" / uuid4().hex).resolve()
        assert target.is_relative_to((root / "artifacts").resolve())
        target.parent.mkdir(parents=True, exist_ok=True)
        config.option.basetemp = str(target)
