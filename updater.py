"""Motorbase updater.

Checks a public GitHub repo for a newer version.txt and, when asked, downloads ONLY the files whose contents differ
from the ones on this PC. Every file it replaces is backed up first to backups/<old version>_<date>/.

Never touched, whatever is in the repo: API keys, settings.json, venv, models, edits, backups, photos, zips.

Publishing a new version (Dave's PC): change the code, bump version.txt, add a line to CHANGES.txt, push to GitHub.
"""
import hashlib, json, os, shutil, time, urllib.request
from datetime import datetime
from pathlib import Path

# ---- set this once: the GitHub repo that holds Motorbase -------------------------------------------------------- #
REPO = "ImDaveAngel/Motorbase"         # the GitHub repo that holds Motorbase
BRANCH = "main"
# ------------------------------------------------------------------------------------------------------------------ #

HERE = Path(__file__).resolve().parent
API = "https://api.github.com/repos/{repo}"
RAW = "https://raw.githubusercontent.com/{repo}/{ref}/{path}"
UA = {"User-Agent": "Motorbase-updater", "Accept": "application/vnd.github+json"}

PROTECTED_FILES = {"gemini_key.txt", "openrouter_key.txt", "settings.json", "updater_state.json"}
PROTECTED_DIRS = ("venv/", ".venv/", "models/", "edits/", "backups/", "__pycache__/", ".git/", ".github/", "tests/")
PROTECTED_EXT = (".zip", ".bak", ".pyc", ".log")

_cache = {"t": 0.0, "info": None}


def configured():
    return "CHANGE-ME" not in REPO


def local_version():
    try:
        return (HERE / "version.txt").read_text(encoding="utf-8").strip() or "0"
    except OSError:
        return "0"


def _vkey(v):
    """'2026.11.26.2' -> (2026, 11, 26, 2) so versions compare properly as numbers."""
    out = []
    for part in str(v).strip().lstrip("vV").split("."):
        digits = "".join(c for c in part if c.isdigit())
        out.append(int(digits) if digits else 0)
    return tuple(out)


def _get(url, timeout=15):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def _blob_sha(data):
    """Git's own fingerprint for a file, so we can compare with the repo without downloading it."""
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def _local_matches(path, sha):
    try:
        data = path.read_bytes()
    except OSError:
        return False
    if _blob_sha(data) == sha:
        return True
    # Git on Windows often stores LF line endings while the PC copy has CRLF: treat those as the same file.
    return b"\r\n" in data and _blob_sha(data.replace(b"\r\n", b"\n")) == sha


def _protected(p):
    low = p.lower()
    return (low in PROTECTED_FILES or low.startswith(PROTECTED_DIRS) or low.endswith(PROTECTED_EXT)
            or ".." in Path(p).parts or Path(p).is_absolute())


def check(force=False):
    """Returns {'ok', 'configured', 'current', 'latest', 'available', 'notes', 'files'} - cached for an hour."""
    if not configured():
        return {"ok": True, "configured": False, "current": local_version(), "available": False}
    if not force and _cache["info"] and time.time() - _cache["t"] < 3600:
        return _cache["info"]
    cur = local_version()
    try:
        repo = API.format(repo=REPO)
        commit = json.loads(_get(f"{repo}/commits/{BRANCH}"))["sha"]
        tree = json.loads(_get(f"{repo}/git/trees/{commit}?recursive=1"))
        latest = _get(RAW.format(repo=REPO, ref=commit, path="version.txt")).decode("utf-8", "replace").strip()
        try:
            notes = _get(RAW.format(repo=REPO, ref=commit, path="CHANGES.txt")).decode("utf-8", "replace")
        except Exception:
            notes = ""
        files = [{"path": e["path"], "sha": e["sha"], "size": e.get("size", 0)}
                 for e in tree.get("tree", []) if e.get("type") == "blob" and not _protected(e["path"])]
        changed = [f for f in files if not _local_matches(HERE / f["path"], f["sha"])]
        info = {"ok": True, "configured": True, "current": cur, "latest": latest, "commit": commit,
                "available": _vkey(latest) > _vkey(cur) and bool(changed),
                "notes": _notes_since(notes, cur), "files": changed}
    except Exception as e:
        info = {"ok": False, "configured": True, "current": cur, "available": False,
                "message": f"Couldn't check for updates ({type(e).__name__}: {e})."}
    _cache.update(t=time.time(), info=info)
    return info


def _notes_since(text, cur):
    """CHANGES.txt: newest first, each version starts with a line like '2026.11.26.2'. Return the ones newer than ours."""
    keep, out, ck = True, [], _vkey(cur)
    for line in text.splitlines():
        s = line.strip()
        if s and s[0].isdigit() and "." in s.split()[0]:
            keep = _vkey(s.split()[0]) > ck
        if keep:
            out.append(line)
    return "\n".join(out).strip()


def apply():
    """Download the changed files, back up the old ones, swap them in. Returns a result dict."""
    info = check(force=True)
    if not info.get("ok"):
        return info
    if not info.get("available"):
        return {"ok": True, "updated": False, "message": "Motorbase is already up to date."}
    commit, cur = info["commit"], info["current"]

    # 1) download everything first and check each file's fingerprint, so a dropped connection changes nothing
    staged = []
    for f in info["files"]:
        data = _get(RAW.format(repo=REPO, ref=commit, path=urllib.request.quote(f["path"])), timeout=60)
        if _blob_sha(data) != f["sha"] and _blob_sha(data.replace(b"\r\n", b"\n")) != f["sha"]:
            return {"ok": False, "message": f"Download of {f['path']} was damaged - nothing was changed. Try again."}
        staged.append((f["path"], data))

    # 2) back up the files we're about to replace
    bdir = HERE / "backups" / f"{cur}_{datetime.now():%Y-%m-%d_%H%M%S}"
    for rel, _ in staged:
        src = HERE / rel
        if src.exists():
            dst = bdir / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    # 3) swap the new files in (write beside, then rename - never a half-written file)
    for rel, data in staged:
        dst = HERE / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".updating")
        tmp.write_bytes(data)
        os.replace(tmp, dst)

    _cache.update(t=0, info=None)
    return {"ok": True, "updated": True, "from": cur, "to": info["latest"],
            "files": [r for r, _ in staged], "backup": str(bdir),
            "message": f"Updated to {info['latest']} ({len(staged)} file{'s' if len(staged) != 1 else ''}). Restarting…"}
