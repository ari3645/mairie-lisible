"""Étape 1 : télécharger les PDF listés dans spike/sources.yaml.

- Ne retélécharge pas un fichier déjà présent.
- Attend 2 secondes entre deux requêtes (collecte respectueuse).
- Note l'empreinte SHA-256 de chaque fichier dans data/raw/manifest.json.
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
            print(f"[déjà là] {doc['id']}")
        else:
            print(f"[téléchargement] {doc['id']} <- {doc['url']}")
            try:
                r = requests.get(doc["url"], headers={"User-Agent": USER_AGENT}, timeout=60)
                r.raise_for_status()
            except requests.RequestException as e:
                print(f"  ERREUR : {e}")
                errors += 1
                continue
            if not r.content.startswith(b"%PDF"):
                print("  ERREUR : la réponse n'est pas un PDF")
                errors += 1
                continue
            target.write_bytes(r.content)
            time.sleep(2)

        manifest[doc["id"]] = {**doc, "sha256": sha256(target), "bytes": target.stat().st_size}

    (RAW / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{len(manifest)} document(s) prêts, {errors} erreur(s).")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
