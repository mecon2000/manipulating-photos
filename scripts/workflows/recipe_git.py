#!/home/rong/openclaw-venv/bin/python3
"""Layer recipes live in git (scripts/workflows/recipes/) as well as in
shared/deconstruct/recipes/ (where /compose reads them).

  recipe_git.py push-all        # shared -> git for every recipe, then commit
  recipe_git.py pull [NAME ...] # git -> shared (fresh machine / after a git pull)

mirror(name) is called by deconstruct.py and layer_compose.py (save recipe) after
they write a recipe: it copies the json (+ breakdown sheet, + _history backups) into
git and commits just those paths. Pushing happens with the next normal push.
"""
import shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
GIT = HERE / "recipes"
SHARED = Path.home() / ".openclaw/workspace/shared/deconstruct/recipes"


def _files(name):
    fs = [SHARED / f"{name}.json", SHARED / f"{name}__breakdown.jpg"]
    fs += sorted((SHARED / "_history").glob(f"{name}.v*.json"))
    return [f for f in fs if f.exists()]


def _copy(src, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)       # 9p/drvfs: copy2 fails on utime/chmod


def mirror(name, commit=True, msg=None):
    """shared -> git for one recipe; commit only its paths. Never raises (a failed
    mirror must not break a recipe save)."""
    try:
        paths = []
        for f in _files(name):
            dst = GIT / f.relative_to(SHARED)
            if dst.suffix == ".jpg" and dst.name.endswith("__breakdown.jpg") and (GIT / f"{name}.ref.jpg").exists():
                continue            # forensic recipes: the git copy keeps the ref, not the sheet
            _copy(f, dst)
            paths.append(str(dst.relative_to(REPO)))
        if commit and paths:
            g = ["git", "-C", str(REPO)]
            subprocess.run(g + ["add", "--", *paths], check=True, capture_output=True)
            if subprocess.run(g + ["diff", "--cached", "--quiet", "--", *paths]).returncode:
                subprocess.run(g + ["commit", "-q", "-m", msg or f"recipe {name}: saved", "--", *paths],
                               check=True, capture_output=True)
        return paths
    except Exception as e:
        print(f"  (recipe not mirrored to git: {e})")
        return []


def pull(names=None):
    for f in sorted(GIT.rglob("*")):
        if f.is_dir():
            continue
        stem = f.name.split(".")[0].split("__")[0]
        if names and stem not in names:
            continue
        rel = f.relative_to(GIT)
        if f.name.endswith(".style.json"):
            continue
        dst = SHARED / (f"{stem}__breakdown.jpg" if f.name.endswith(".ref.jpg") else rel)
        _copy(f, dst)
        print("->", dst)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "push-all":
        names = sorted(p.stem for p in SHARED.glob("*.json"))
        for n in names:
            print(n, mirror(n, commit=False))
        print("now commit scripts/workflows/recipes/")
    elif cmd == "pull":
        pull(sys.argv[2:] or None)
    else:
        sys.exit(__doc__)
