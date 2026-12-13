"""Step 1: download the PDFs listed in spike/sources.yaml.

- Skips files that are already present.
- Waits 2 seconds between requests (polite crawling).
- Records each file's SHA-256 fingerprint in data/raw/manifest.json.
"""

import hashlib
import json
import sys
import time

import requests
import yaml

from common import RAW, SPIKE, USER_AGENT


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    sources = yaml.safe_load((SPIKE / "sources.yaml").read_text(encoding="utf-8"))
    manifest = {}
    errors = 0

    for doc in sources["documents"]:
        target = RAW / f"{doc['id']}.pdf"
        if target.exists():
            print(f"[cached] {doc['id']}")
        else:
            print(f"[download] {doc['id']} <- {doc['url']}")
            try:
                r = requests.get(doc["url"], headers={"User-Agent": USER_AGENT}, timeout=60)
                r.raise_for_status()
            except requests.RequestException as e:
                print(f"  ERROR: {e}")
                errors += 1
                continue
            if not r.content.startswith(b"%PDF"):
                print("  ERROR: the response is not a PDF")
                errors += 1
                continue
            target.write_bytes(r.content)
            time.sleep(2)

        manifest[doc["id"]] = {**doc, "sha256": sha256(target), "bytes": target.stat().st_size}

    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(manifest)} document(s) ready, {errors} error(s).")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
