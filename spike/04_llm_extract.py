"""Étape 4 : faire extraire les informations de chaque délibération par l'IA.

Modèle : Qwen3-4B-Instruct-2507, quantifié en 4 bits (GGUF), exécuté sur
processeur avec llama.cpp. La sortie est contrainte par un schéma JSON :
le modèle ne peut pas produire autre chose qu'un JSON valide.

Par défaut, on ne traite que les délibérations présentes dans
spike/annotations.csv (celles qu'on sait évaluer).

Variables d'environnement facultatives :
  MODEL_REPO  (défaut : unsloth/Qwen3-4B-Instruct-2507-GGUF)
  MODEL_FILE  (défaut : *Q4_K_M.gguf)

Usage : python spike/04_llm_extract.py [--all] [--limit N]
Résultat : data/out/predictions.jsonl
"""

import argparse
import csv
import json
import os
import time
from typing import Literal, Optional

from llama_cpp import Llama
from pydantic import BaseModel, Field, ValidationError
from rapidfuzz import fuzz

from common import OUT, SEG, SPIKE, THEMES

MAX_CHARS = 12000  # au-delà, on tronque (rare pour une délibération)

Theme = Literal[tuple(THEMES)]  # type: ignore[valid-type]


class Deliberation(BaseModel):
    titre: str = Field(description="Objet de la délibération, en une ligne")
    theme: Theme
    resultat: Literal["adoptee", "rejetee", "prend_acte", "inconnu"]
    unanimite: bool
    pour: Optional[int] = Field(description="Nombre de voix pour, null si non indiqué")
    contre: Optional[int] = Field(description="Nombre de voix contre, null si non indiqué")
    abstention: Optional[int] = Field(description="Nombre d'abstentions, null si non indiqué")
    ne_prend_pas_part: Optional[int] = Field(description="Élus ne prenant pas part au vote, null si non indiqué")
    resume: str = Field(description="Résumé en 2 phrases maximum, en langage simple")
    citation_vote: str = Field(description="Phrase recopiée mot pour mot du texte qui donne le résultat du vote")


SYSTEM = f"""Tu extrais des informations de délibérations de conseils municipaux français.
Règles :
- Réponds uniquement à partir du texte fourni. N'invente rien.
- Si un nombre n'est pas écrit dans le texte, mets null.
- « à l'unanimité » : unanimite = true. « à la majorité » : unanimite = false.
- « prend acte » sans vote : resultat = "prend_acte".
- Le texte vient d'une OCR et peut contenir des erreurs (« Ie » pour « le », « déIibéré »). Corrige-les mentalement.
- theme : choisis un seul thème parmi {", ".join(THEMES)}.
- citation_vote : recopie exactement la phrase du texte qui donne le vote."""


def load_targets(use_all):
    segments = []
    for f in sorted(SEG.glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            segments.append(json.loads(line))
    if use_all:
        return segments
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        wanted = {row["ref"] for row in csv.DictReader(fh)}
    targets = [s for s in segments if s["ref"] in wanted]
    missing = wanted - {s["ref"] for s in targets}
    if missing:
        print(f"⚠ références annotées introuvables après découpage : {sorted(missing)}")
    return targets


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="traiter toutes les délibérations découpées")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    targets = load_targets(args.all)
    if args.limit:
        targets = targets[: args.limit]
    print(f"{len(targets)} délibération(s) à traiter")

    t0 = time.time()
    llm = Llama.from_pretrained(
        repo_id=os.environ.get("MODEL_REPO", "unsloth/Qwen3-4B-Instruct-2507-GGUF"),
        filename=os.environ.get("MODEL_FILE", "*Q4_K_M.gguf"),
        n_ctx=8192,
        n_threads=os.cpu_count(),
        verbose=False,
    )
    print(f"Modèle chargé en {time.time() - t0:.0f} s")

    schema = Deliberation.model_json_schema()
    out_path = OUT / "predictions.jsonl"
    with open(out_path, "w", encoding="utf-8") as out:
        for i, seg in enumerate(targets, 1):
            texte = seg["texte"][:MAX_CHARS]
            start = time.time()
            response = llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": f"Délibération {seg['ref']} :\n\n{texte}"},
                ],
                response_format={"type": "json_object", "schema": schema},
                temperature=0,
                max_tokens=700,
            )
            seconds = round(time.time() - start, 1)
            raw = response["choices"][0]["message"]["content"]

            record = {"document": seg["document"], "ref": seg["ref"], "secondes": seconds}
            try:
                data = Deliberation.model_validate_json(raw).model_dump()
                # La citation existe-t-elle vraiment dans le texte source ?
                score = fuzz.partial_ratio(data["citation_vote"].lower(), texte.lower())
                record.update(data, citation_trouvee=score >= 90, citation_score=score, valide=True)
            except ValidationError as e:
                record.update(valide=False, erreur=str(e)[:500], brut=raw[:1000])

            out.write(json.dumps(record, ensure_ascii=False) + "\n")
            out.flush()
            print(f"[{i}/{len(targets)}] {seg['ref']} : {seconds} s, valide={record['valide']}")

    print(f"Terminé en {time.time() - t0:.0f} s -> {out_path}")


if __name__ == "__main__":
    main()
