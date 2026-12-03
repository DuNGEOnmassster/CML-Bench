"""Prepare a verified public Atlas build for the existing temporary Vercel project."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile

EXPLORER = Path(__file__).resolve().parents[1]
PROJECT_ID = "prj_GLyn9qng9XuEXROwTmc3fefnoMJg"


def public_files(data, manifest):
    files = {"manifest.json"}
    detail_column = manifest["columns"].index("detail_file")

    def load(name, prefix, suffix):
        if not re.fullmatch(prefix + r"-[0-9a-f]{20}\." + suffix, name):
            raise ValueError(f"Invalid public asset name: {name}")
        raw = (data / name).read_bytes()
        if hashlib.sha256(raw).hexdigest()[:20] != name.split("-")[1].split(".")[0]:
            raise ValueError(f"Asset content has changed: {name}")
        files.add(name)
        return json.loads(gzip.decompress(raw) if suffix == "bin" else raw)

    for shard in manifest["shards"]:
        for row in load(shard["file"], "catalog", "bin"):
            name = row[detail_column]
            if not name or name in files:
                continue
            edition = load(name, "edition", "bin")
            if not edition.get("provenance_url", "").startswith("/data/catalog/"):
                raise ValueError(f"Missing public source receipt: {name}")
            load(edition["provenance_url"].removeprefix("/data/catalog/"), "provenance", "json")
    return files


def stage(project):
    vercel = project / ".vercel"
    binding = json.loads((vercel / "project.json").read_bytes())
    if binding["projectId"] != PROJECT_ID:
        raise ValueError("The directory is not linked to the Atlas temporary project.")
    build = EXPLORER / "dist"
    data = build / "data/catalog"
    manifest = json.loads((data / "manifest.json").read_bytes())
    if manifest["audience"] != "public" or not manifest["complete"]:
        raise ValueError("Rebuild from a complete public export before uploading.")
    if (data / "manifest.json").read_bytes() != (EXPLORER / "public/data/catalog/manifest.json").read_bytes():
        raise ValueError("The Vite build predates the latest export.")
    with tempfile.TemporaryDirectory(dir=vercel) as scratch:
        out = Path(scratch) / "output"
        static = out / "static"
        static.mkdir(parents=True)
        shutil.copyfile(build / "index.html", static / "index.html")
        (static / "assets").mkdir()
        for path in (build / "assets").iterdir():
            if re.fullmatch(r"index-[A-Za-z0-9_-]+\.(?:css|js)", path.name):
                shutil.copyfile(path, static / "assets" / path.name)
        public_catalog = static / "data/catalog"
        public_catalog.mkdir(parents=True)
        for name in public_files(data, manifest):
            shutil.copyfile(data / name, public_catalog / name)
        config = {"version": 3, "routes": [
            {"src": r"/data/catalog/manifest\.json", "headers": {"Cache-Control": "public, max-age=0, must-revalidate"}, "continue": True},
            {"handle": "filesystem"},
        ]}
        (out / "config.json").write_text(json.dumps(config))
        target = vercel / "output"
        previous = Path(scratch) / "previous"
        if target.exists():
            target.rename(previous)
        try:
            out.rename(target)
        except OSError:
            if previous.exists():
                previous.rename(target)
            raise
    print(json.dumps({"catalog": manifest["total"], "coverage": manifest["coverage"]}, ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("project", type=Path)
    stage(parser.parse_args().project.resolve())
