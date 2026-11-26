"""Small boto3 S3 helper for Anyscale jobs (no awscli needed). Credentials: the node's role on Anyscale; locally the
usual boto3 chain (e.g. AWS_PROFILE). A file:///abs/dir URI stands in for S3 in local tests of the job scripts.

    python anyscale/jobs/s3util.py download s3://bucket/prefix/ckpt <local dir>   # every object under the prefix
    python anyscale/jobs/s3util.py upload <file | dir> s3://bucket/prefix [--exclude 'images/*' ...]
    python anyscale/jobs/s3util.py exists s3://bucket/prefix                       # exit 0 if anything is under it
    python anyscale/jobs/s3util.py put-text s3://bucket/key '<text>'

Used by anyscale/jobs/eval_vla.sh, which is submitted from the roborl root with (dry run without --submit):

    .venv/bin/python anyscale/submit.py vla-eval --instance g6.xlarge --hours 2 \
        --pip torch==2.9.0,transformers==4.57.1,scipy,msgpack,websockets,boto3,matplotlib,imageio-ffmpeg,uv \
        -- bash anyscale/jobs/eval_vla.sh <s3 ckpt uri> <run name> <episodes per task>
"""
from __future__ import annotations

import fnmatch
import mimetypes
import shutil
import sys
from pathlib import Path, PurePosixPath

CONTENT_TYPES = {".mp4": "video/mp4", ".gif": "image/gif", ".png": "image/png", ".json": "application/json",
                 ".jsonl": "application/json", ".csv": "text/csv", ".log": "text/plain", ".txt": "text/plain"}


def split(uri: str) -> tuple[str, str]:
    if not uri.startswith("s3://"):
        raise SystemExit(f"not an s3:// URI: {uri}")
    bucket, _, key = uri[5:].partition("/")
    if not bucket:
        raise SystemExit(f"no bucket in {uri}")
    return bucket, key


def client():
    import boto3

    return boto3.client("s3")


def keys_under(s3, bucket: str, prefix: str):
    for page in s3.get_paginator("list_objects_v2").paginate(Bucket=bucket, Prefix=prefix):
        for obj in page.get("Contents", []):
            yield obj["Key"], obj["Size"]


def local(uri: str) -> Path | None:
    return Path(uri[len("file://"):]) if uri.startswith("file://") else None


def files_under(src: Path, exclude: list[str]) -> list[tuple[Path, str]]:
    out = []
    for f in sorted(p for p in src.rglob("*") if p.is_file()):
        rel = f.relative_to(src).as_posix()
        if not any(fnmatch.fnmatch(rel, pat) for pat in exclude):
            out.append((f, rel))
    return out


def download(uri: str, dest: str) -> None:
    """Everything under the prefix `uri`/ into `dest` (relative paths kept); a URI naming one object downloads that
    object into `dest`."""
    if local(uri) is not None:
        src = local(uri)
        if src.is_dir():
            shutil.copytree(src, dest, dirs_exist_ok=True)
        else:
            Path(dest).mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, Path(dest) / src.name)
        print(f"copied {uri} -> {dest}")
        return
    s3, (bucket, key) = client(), split(uri)
    dest_p = Path(dest).resolve()
    prefix = key.rstrip("/") + "/" if key else ""
    objs = list(keys_under(s3, bucket, prefix))
    if not objs and key:  # a single object
        objs = [(k, n) for k, n in keys_under(s3, bucket, key) if k == key]
        prefix = key.rsplit("/", 1)[0] + "/" if "/" in key else ""
    objs = [(k, n) for k, n in objs if not k.endswith("/")]  # skip "directory" placeholder objects
    if not objs:
        raise SystemExit(f"nothing at {uri}")
    total = 0
    for k, n in objs:
        rel = PurePosixPath(k[len(prefix):])
        if rel.is_absolute() or ".." in rel.parts or not rel.parts:
            raise SystemExit(f"refusing key outside the prefix: {k}")
        out = dest_p.joinpath(*rel.parts)
        out.parent.mkdir(parents=True, exist_ok=True)
        s3.download_file(bucket, k, str(out))
        total += n
    print(f"downloaded {len(objs)} object(s), {total / 1e6:.1f} MB: {uri} -> {dest_p}")


def upload(src: str, uri: str, exclude: list[str]) -> None:
    """A file to `uri` (or to `uri`/<name> if `uri` ends with '/'); a directory recursively under `uri`/."""
    src_p = Path(src)
    if not src_p.exists():
        raise SystemExit(f"no such file or directory: {src}")
    if local(uri) is not None:
        dst = local(uri)
        pairs = ([(src_p, dst / src_p.name if uri.endswith("/") else dst)] if src_p.is_file()
                 else [(f, dst / rel) for f, rel in files_under(src_p, exclude)])
        for f, d in pairs:
            d.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, d)
        print(f"copied {len(pairs)} file(s): {src} -> {uri}")
        return
    s3, (bucket, key) = client(), split(uri)
    if src_p.is_file():
        files = [(src_p, key + src_p.name if key.endswith("/") or not key else key)]
    else:
        base = key.rstrip("/")
        files = [(f, f"{base}/{rel}" if base else rel) for f, rel in files_under(src_p, exclude)]
    total = 0
    for f, k in files:
        ctype = CONTENT_TYPES.get(f.suffix.lower()) or mimetypes.guess_type(f.name)[0] or "application/octet-stream"
        s3.upload_file(str(f), bucket, k, ExtraArgs={"ContentType": ctype})
        total += f.stat().st_size
    print(f"uploaded {len(files)} file(s), {total / 1e6:.1f} MB: {src} -> s3://{bucket}/{key}")


def exists(uri: str) -> int:
    if local(uri) is not None:
        return 0 if local(uri).is_dir() and any(p.is_file() for p in local(uri).rglob("*")) else 1
    s3, (bucket, key) = client(), split(uri)
    resp = s3.list_objects_v2(Bucket=bucket, Prefix=key.rstrip("/") + "/" if key else "", MaxKeys=1)
    return 0 if resp.get("KeyCount", 0) > 0 else 1


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print(__doc__)
        return 2
    cmd, rest = argv[0], argv[1:]
    if cmd == "download" and len(rest) == 2:
        download(*rest)
    elif cmd == "upload" and len(rest) >= 2:
        exclude = [rest[i + 1] for i, x in enumerate(rest) if x == "--exclude" and i + 1 < len(rest)]
        upload(rest[0], rest[1], exclude)
    elif cmd == "exists" and len(rest) == 1:
        return exists(rest[0])
    elif cmd == "put-text" and len(rest) == 2 and local(rest[0]) is not None:
        local(rest[0]).parent.mkdir(parents=True, exist_ok=True)
        local(rest[0]).write_text(rest[1])
    elif cmd == "put-text" and len(rest) == 2:
        bucket, key = split(rest[0])
        client().put_object(Bucket=bucket, Key=key, Body=rest[1].encode(), ContentType="application/json"
                            if key.endswith(".json") else "text/plain")
        print(f"wrote s3://{bucket}/{key}")
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
