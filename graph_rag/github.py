"""Fetches documentation from a GitHub link into the cache folder."""
from __future__ import annotations

import json
import re
import shutil
import sys
import tarfile
import tempfile
import urllib.error
import urllib.request
from pathlib import Path, PurePosixPath

_LINK = re.compile(
    r"https?://(?:www\.)?github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?"
    r"(?:/(?:tree|blob)/(.+?))?/?"
)
_LARGEST_FILE = 5_000_000


def is_link(path: str) -> bool:
    return path.startswith(("https://", "http://"))


def fetch(link: str, suffixes: set[str], cache: Path) -> tuple[str, Path]:
    """Downloads the text files behind a link. Returns a short name for them and where they are.

    A link to a repository without a folder means its docs folder, if it has one. The copy in the
    cache is used again for as long as GitHub says that nothing changed, or cannot be reached.
    """
    match = _LINK.fullmatch(link.split("#")[0].split("?")[0])
    if not match:
        raise ValueError(f"not a link to a GitHub repository or folder: {link}")
    owner, repo, rest = match.groups()
    parts = rest.split("/") if rest else ["HEAD"]
    # In tree/stable/5.2.x/docs, only GitHub knows how much of that is the branch.
    for length in range(1, min(len(parts), 4) + 1):
        ref, inside = "/".join(parts[:length]), "/".join(parts[length:])
        folder = cache / "github" / owner / repo / re.sub(r"[^\w.-]", "_", ref)
        if _update(f"https://codeload.github.com/{owner}/{repo}/tar.gz/{ref}", folder, suffixes):
            break
    else:
        raise FileNotFoundError(f"GitHub has nothing public at {link}")

    files = folder / "files"
    if inside:
        target = files / inside
        if ".." in PurePosixPath(inside).parts or not target.exists():
            raise FileNotFoundError(f"{owner}/{repo} has no documents in {inside}")
        return f"{repo}/{inside}", target
    for name in ("docs", "doc", "documentation"):
        if (files / name).is_dir():
            print(f"Using the {name} folder of {owner}/{repo}. Link to another folder to use that.", file=sys.stderr)
            return f"{repo}/{name}", files / name
    return repo, files


def _update(url: str, folder: Path, suffixes: set[str]) -> bool:
    """Brings the copy in `folder` up to date. Returns False if there is no such thing."""
    note = folder / "source.json"
    known = json.loads(note.read_text(encoding="utf-8")) if note.exists() else {}
    request = urllib.request.Request(url, headers={"If-None-Match": known["etag"]} if known.get("etag") else {})
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            print(f"Downloading {url}", file=sys.stderr)
            folder.parent.mkdir(parents=True, exist_ok=True)
            fresh = Path(tempfile.mkdtemp(dir=folder.parent))
            try:
                _extract(response, fresh / "files", suffixes)
                (fresh / "source.json").write_text(json.dumps({"etag": response.headers.get("ETag")}), encoding="utf-8")
                shutil.rmtree(folder, ignore_errors=True)
                fresh.rename(folder)
            finally:
                shutil.rmtree(fresh, ignore_errors=True)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return False
        if error.code != 304 and not known:
            raise ConnectionError(f"GitHub answered {error.code} for {url}") from error
    except (urllib.error.URLError, TimeoutError) as error:
        if not known:
            raise ConnectionError(f"could not download {url}: {error}") from error
        print("GitHub cannot be reached, using the copy from last time.", file=sys.stderr)
    return True


def _extract(stream, target: Path, suffixes: set[str]) -> None:
    """Writes the text files of a tar archive to `target`, dropping its top folder."""
    target.mkdir()
    with tarfile.open(fileobj=stream, mode="r|gz") as archive:
        for member in archive:
            path = PurePosixPath(member.name)
            parts = path.parts[1:]
            if not (member.isfile() and parts and path.suffix.lower() in suffixes and member.size <= _LARGEST_FILE):
                continue
            if path.is_absolute() or any(p == ".." or "\\" in p or ":" in p for p in parts):
                continue
            destination = target.joinpath(*parts)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(archive.extractfile(member).read())
