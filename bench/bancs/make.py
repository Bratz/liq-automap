"""The BaNCS target tables of raw/ (four IDS workbooks and the data CSVs that came with them, synthetic) as target
folders, one per table, read the way the site reads an upload (Admin > Target tables: Add metadata, then Add data).
BP_ADDRESS has its names only: its CSV lacks two columns its workbook lists, and is refused, as on the site.

  python bench/bancs/make.py      writes bench/bancs/<TABLE>/ (run from the repository root)
"""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
_tmp = tempfile.mkdtemp()
os.environ["DATABASE_URL"] = "sqlite:///" + os.path.join(_tmp, "make.db").replace("\\", "/")
os.environ["LIQ_MODEL_DIR"] = os.path.join(_tmp, "model")
sys.path.insert(0, str(HERE.parent.parent))

from fastapi.testclient import TestClient  # noqa: E402

import api.main as main  # noqa: E402
import automap  # noqa: E402
import db  # noqa: E402


def make():
    client = TestClient(main.app)
    main.ADMIN_PASSWORD = "make"
    auth = {"Authorization": "Bearer " + client.post("/api/v1/login", json={"password": "make"}).json()["token"]}
    files = lambda pattern: [("file", (p.name, p.read_bytes())) for p in sorted((HERE / "raw").glob(pattern))]
    read = client.post("/api/v1/targets/zip/read", files=files("*.xlsx"), headers=auth).json()
    tables = [f["table"] for f in read["files"] if not f.get("problem")]
    client.post("/api/v1/targets/zip", files=files("*.xlsx"), data={"roles": json.dumps(read["roles"]), "tables": json.dumps(tables)}, headers=auth).raise_for_status()
    got = client.post("/api/v1/targets/data/read", files=files("*.CSV"), headers=auth).json()
    pairs = {f["file"]: f["guess"] for f in got["files"] if not f.get("problem") and f.get("guess")}
    client.post("/api/v1/targets/data", files=files("*.CSV"), data={"pairs": json.dumps(pairs)}, headers=auth).raise_for_status()
    for table, t in db.targets().items():
        d = HERE / table
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir()
        for name, text in {f"{table}.csv": t["data"], automap.DATATYPES_FILE: t["dictionary"], automap.CODES_FILE: t["codes"], f"{table}.txt": t["spec"]}.items():
            if text:
                (d / name).write_text(text, encoding="utf-8", newline="\n")
        print(table, "with data" if main._has_data(t) else "names only")


if __name__ == "__main__":
    make()
