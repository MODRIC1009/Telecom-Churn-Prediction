import sqlite3
from backend.audit import audit


def test_repeatable_snapshot(tmp_path):
    target = tmp_path / "audit.db"
    first = audit(target)
    assert first == audit(target)
    with sqlite3.connect(target) as db:
        assert db.execute("select count(*) from observations").fetchone()[0] == 780
        assert db.execute("select count(*) from review where reason='missing'").fetchone()[0] > 0
        assert db.execute("select count(*) from review where reason='unusual growth'").fetchone()[0] > 0
