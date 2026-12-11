"""Content-checked build artifacts. Full-wave result reuse is not enabled."""
import hashlib
import json
from pathlib import Path


class BuildCache:
    def __init__(self, root):
        self.root = Path(root)

    @staticmethod
    def _key(identity):
        if not isinstance(identity,str) or len(identity)!=64 or any(c not in "0123456789abcdef" for c in identity):
            raise ValueError("SHA256 identity required")
        return identity

    def store(self, evidence, artifacts):
        identity = self._key(evidence["identity"])
        if evidence.get("maturity") != "BUILD_VERIFIED" or evidence.get("native_validation") is not True:
            raise ValueError("successful native build evidence required")
        if evidence.get("solve_completed") is not False:
            raise ValueError("solve evidence must use a separate future characterized cache")
        if not artifacts:
            raise ValueError("native artifacts required")
        files=[]
        for artifact in artifacts:
            path=Path(artifact).resolve(strict=True)
            files.append({"path":str(path),"sha256":hashlib.sha256(path.read_bytes()).hexdigest()})
        self.root.mkdir(parents=True,exist_ok=True)
        target=self.root/(identity+".json")
        with target.open("x",encoding="utf-8") as stream:
            json.dump({"evidence":evidence,"artifacts":files},stream,ensure_ascii=False,indent=2)

    def lookup(self, identity):
        path=self.root/(self._key(identity)+".json")
        if not path.is_file():
            return None
        record=json.loads(path.read_text(encoding="utf-8"))
        if record["evidence"]["identity"]!=identity:
            return None
        for artifact in record["artifacts"]:
            file=Path(artifact["path"])
            if not file.is_file() or hashlib.sha256(file.read_bytes()).hexdigest()!=artifact["sha256"]:
                return None
        return record
