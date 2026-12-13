#!/home/rong/openclaw-venv/bin/python3
"""The vibe a model gives in a session ("freedom, powerful woman, kicks her way up"): kept in the
photo catalog DB so every piece made from that session can tell the same story.

Table `vibes` (created on first write): one row per model + session; session_id NULL = the
model's default, used when her session has none. The owner gives vibes per model per session;
when there is none, ASK — don't invent one.

    vibes.py get  --model Michaela [--photo /path/to/BLD_2144.jpg]
    vibes.py set  --model Michaela --vibe "..." [--photo P | --session-id 15 | --default]
    vibes.py list [--model Michaela]
"""
import argparse, sqlite3, sys, time
from pathlib import Path

DB = Path.home() / "gitrep/photo-catalogging/data/photo-catalog.db"
PHOTOS = Path.home() / ".openclaw/workspace/_photos"


def _db(write=False):
    if not write:
        return sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    c = sqlite3.connect(DB)
    c.execute("""CREATE TABLE IF NOT EXISTS vibes (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        model_id INTEGER REFERENCES models(id),
        session_id INTEGER REFERENCES sessions(id),     -- NULL = the model's default
        vibe TEXT NOT NULL,
        source TEXT,
        updated TEXT,
        UNIQUE(model_id, session_id))""")
    return c


def model_of(photo) -> str | None:
    """'Michaela' from ~/.openclaw/workspace/_photos/Michaela/..."""
    try:
        return Path(photo).resolve().relative_to(PHOTOS.resolve()).parts[0]
    except (ValueError, TypeError):
        return None


def _model_id(c, model):
    r = c.execute("SELECT id FROM models WHERE name = ? COLLATE NOCASE", (model,)).fetchone() or \
        c.execute("SELECT id FROM models WHERE name LIKE ? ORDER BY length(name)", (model + "%",)).fetchone()
    return r[0] if r else None


def session_of(c, model_id, photo) -> int | None:
    """Her session this photo belongs to, by file number (BLD_2144 -> BLD_2144.CR3), within her sessions."""
    if not photo or model_id is None:
        return None
    stem = Path(photo).stem.split("-")[0].split("__")[0]
    r = c.execute("""SELECT p.session_id FROM photos p JOIN sessions s ON s.id = p.session_id
                     WHERE s.model_id = ? AND (p.filename LIKE ? OR p.filename LIKE ?)
                     ORDER BY s.date DESC""", (model_id, stem + ".%", stem + "-%")).fetchone()
    return r[0] if r else None


def get(model, photo=None) -> dict | None:
    """{'vibe', 'session_id' (None = model default), 'scope'} or None when nothing is known."""
    if not DB.exists():
        return None
    c = _db()
    try:
        if not c.execute("SELECT 1 FROM sqlite_master WHERE name='vibes'").fetchone():
            return None
        mid = _model_id(c, model)
        if mid is None:
            return None
        sid = session_of(c, mid, photo)
        if sid is not None:
            r = c.execute("SELECT vibe FROM vibes WHERE model_id=? AND session_id=?", (mid, sid)).fetchone()
            if r:
                return {"vibe": r[0], "session_id": sid, "scope": "session"}
        r = c.execute("SELECT vibe FROM vibes WHERE model_id=? AND session_id IS NULL", (mid,)).fetchone()
        return {"vibe": r[0], "session_id": None, "scope": "model", "photo_session": sid} if r else None
    finally:
        c.close()


def put(model, vibe, photo=None, session_id=None, default=False, source="owner") -> dict:
    c = _db(write=True)
    try:
        mid = _model_id(c, model)
        if mid is None:
            raise SystemExit(f"no model '{model}' in the photo catalog")
        sid = None if default else (session_id or session_of(c, mid, photo))
        c.execute("DELETE FROM vibes WHERE model_id=? AND session_id IS ?", (mid, sid))
        c.execute("INSERT INTO vibes (model_id, session_id, vibe, source, updated) VALUES (?,?,?,?,?)",
                  (mid, sid, vibe.strip(), source, time.strftime("%F %T")))
        c.commit()
        return {"model_id": mid, "session_id": sid, "vibe": vibe.strip()}
    finally:
        c.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("get"); g.add_argument("--model", required=True); g.add_argument("--photo")
    s = sub.add_parser("set"); s.add_argument("--model", required=True); s.add_argument("--vibe", required=True)
    s.add_argument("--photo"); s.add_argument("--session-id", type=int); s.add_argument("--default", action="store_true")
    l = sub.add_parser("list"); l.add_argument("--model")
    a = ap.parse_args()
    if a.cmd == "get":
        v = get(a.model, a.photo)
        print(v["vibe"] + f"  [{v['scope']}]" if v else f"NO VIBE for {a.model} — ask the owner")
        sys.exit(0 if v else 3)
    if a.cmd == "set":
        print(put(a.model, a.vibe, a.photo, a.session_id, a.default))
    if a.cmd == "list":
        c = _db()
        q = """SELECT m.name, v.session_id, s.folder_path, v.vibe FROM vibes v JOIN models m ON m.id=v.model_id
               LEFT JOIN sessions s ON s.id=v.session_id""" + (" WHERE m.name LIKE ?" if a.model else "")
        for r in c.execute(q, ((a.model + "%",) if a.model else ())):
            print(r)


if __name__ == "__main__":
    main()
