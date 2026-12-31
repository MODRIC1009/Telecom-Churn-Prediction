"""Package only the production web assets, help and the loopback server."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root=Path(__file__).resolve().parents[1]
files=[p for p in (root/"out").rglob("*") if p.is_file()]
files.extend(root/n for n in ["scripts/serve.cjs","Start-GulfSignal.cmd","README.md","docs/MODEL.md","docs/RESULTS.md","docs/dashboard.png"])
archive=root/"GulfSignal-local.zip"
with ZipFile(archive,"w",ZIP_DEFLATED) as z:
    for file in files:
        z.write(file,file.relative_to(root))
with ZipFile(archive) as z:
    assert z.testzip() is None and "out/index.html" in z.namelist()
    assert not any(x.endswith((".pkl",".csv",".env")) for x in z.namelist())
    print(len(z.namelist()),"entries verified",archive.stat().st_size,"bytes")
