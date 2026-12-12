"""Étape 5 : comparer les réponses de l'IA aux annotations faites à la main.

Mesures :
  - vote juste : résultat + unanimité + nombres pour / contre / abstentions ;
  - thème juste ;
  - citation retrouvée dans le texte source (garde-fou contre les inventions) ;
  - temps de traitement par délibération.

Portes de qualité du dossier de cadrage : votes ≥ 98 %, thèmes ≥ 85 %.
Résultat : data/out/rapport.md (et résumé dans l'onglet de l'exécution GitHub).
"""

import csv
import json
import os
import statistics

from common import OUT, SPIKE

SEUIL_VOTE = 0.98
SEUIL_THEME = 0.85


def as_int(value):
    if value in (None, ""):
        return None
    return int(value)


def zero_if_none(value):
    return 0 if value is None else value


def vote_ok(gold, pred):
    if pred.get("resultat") != gold["resultat"]:
        return False
    if gold["resultat"] == "prend_acte":
        return True
    if gold["unanimite"]:
        return bool(pred.get("unanimite")) and not zero_if_none(pred.get("contre")) and not zero_if_none(pred.get("abstention"))
    return (
        not pred.get("unanimite")
        and pred.get("pour") == gold["pour"]
        and zero_if_none(pred.get("contre")) == zero_if_none(gold["contre"])
        and zero_if_none(pred.get("abstention")) == zero_if_none(gold["abstention"])
    )


def main():
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        gold = {}
        for row in csv.DictReader(fh):
            gold[row["ref"]] = {
                **row,
                "unanimite": row["unanimite"].strip().lower() == "oui",
                "pour": as_int(row["pour"]),
                "contre": as_int(row["contre"]),
                "abstention": as_int(row["abstention"]),
            }

    preds = {}
    path = OUT / "predictions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            preds[p["ref"]] = p

    lines, n_vote, n_theme, n_cit, n_valid, secs = [], 0, 0, 0, 0, []
    for ref, g in gold.items():
        p = preds.get(ref)
        if p is None:
            lines.append(f"| {ref} | absent | | | | |")
            continue
        secs.append(p["secondes"])
        if not p.get("valide"):
            lines.append(f"| {ref} | JSON invalide | | | | {p['secondes']} |")
            continue
        n_valid += 1
        v, t, c = vote_ok(g, p), p["theme"] == g["theme"], bool(p.get("citation_trouvee"))
        n_vote += v
        n_theme += t
        n_cit += c
        detail = f"{p['resultat']}, unan={p['unanimite']}, {p.get('pour')}/{p.get('contre')}/{p.get('abstention')}"
        lines.append(
            f"| {ref} | {'✅' if v else '❌'} {detail} | {'✅' if t else '❌'} {p['theme']} (attendu : {g['theme']}) "
            f"| {'✅' if c else '❌'} | {p['secondes']} |"
        )

    total = len(gold)
    pv, pt = n_vote / total, n_theme / total
    non_verifiees = sum(1 for g in gold.values() if g.get("verifie", "").strip().lower() != "oui")

    report = [
        "# Test de faisabilité : résultats",
        "",
        f"- Délibérations évaluées : {total} (traitées par l'IA : {len(preds)}, JSON valides : {n_valid})",
        f"- **Votes justes : {pv:.0%}** (porte : {SEUIL_VOTE:.0%}) {'✅' if pv >= SEUIL_VOTE else '❌'}",
        f"- **Thèmes justes : {pt:.0%}** (porte : {SEUIL_THEME:.0%}) {'✅' if pt >= SEUIL_THEME else '❌'}",
        f"- Citations retrouvées dans le texte : {n_cit}/{total}",
    ]
    if secs:
        report.append(f"- Temps par délibération : médiane {statistics.median(secs):.0f} s, max {max(secs):.0f} s")
    if non_verifiees:
        report.append(f"- ⚠ {non_verifiees} annotation(s) pas encore vérifiée(s) à la main (colonne `verifie`)")
    report += [
        "",
        "| Réf. | Vote (résultat, unanimité, pour/contre/abst.) | Thème | Citation | Secondes |",
        "| --- | --- | --- | --- | --- |",
        *lines,
    ]

    text = "\n".join(report) + "\n"
    (OUT / "rapport.md").write_text(text, encoding="utf-8")
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
