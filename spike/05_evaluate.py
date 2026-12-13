"""Step 5: compare the extraction with the hand-checked annotations.

Two splits in spike/annotations.csv:
  - dev:  deliberations used to write and tune the rules and the prompt;
  - test: deliberations never used for tuning. Only this score says how well
          the pipeline will do on new documents.

Metrics:
  - correct vote: result + unanimity + numbers for / against / abstentions / not voting;
  - main theme, strict (exactly the annotated main theme) and accepted (the
    annotated main theme or one of its annotated secondary themes);
  - main theme chosen by the model alone, before any rule (accepted), to see
    whether the rules still help;
  - secondary themes: precision (share of predicted secondary themes that are right:
    the annotated main or secondary themes) and recall (share of annotated secondary
    themes that were found, as main or secondary);
  - review flag: how many deliberations are flagged, and how many of the
    wrong main themes the flag catches;
  - vote sentence found in the source text;
  - deliberations missing after segmentation;
  - processing time per deliberation.

Quality gates from the scoping document: votes >= 98 %, accepted themes >= 85 % (on test).
Output: data/out/report.md (also shown in the GitHub Actions run summary).
"""

import csv
import json
import os
import statistics

from common import OUT, SPIKE

VOTE_GATE = 0.98
THEME_GATE = 0.85


def as_int(value):
    if value in (None, ""):
        return None
    return int(value)


def zero_if_none(value):
    return 0 if value is None else value


def vote_ok(gold, pred):
    if pred.get("result") != gold["result"]:
        return False
    if gold["result"] == "noted":
        return True
    if zero_if_none(pred.get("not_voting")) != zero_if_none(gold["not_voting"]):
        return False
    if gold["unanimous"]:
        return bool(pred.get("unanimous"))
    return (
        not pred.get("unanimous")
        and pred.get("votes_for") == gold["votes_for"]
        and zero_if_none(pred.get("votes_against")) == zero_if_none(gold["votes_against"])
        and zero_if_none(pred.get("abstentions")) == zero_if_none(gold["abstentions"])
    )


def fmt_vote(p):
    if p.get("unanimous"):
        s = "unanimous"
    elif p.get("result") == "noted":
        s = "noted"
    else:
        s = f"{p.get('votes_for')}/{p.get('votes_against')}/{p.get('abstentions')}"
    if p.get("not_voting"):
        s += f", {p['not_voting']} not voting"
    return f"{p.get('result')} ({s})"


def load_gold():
    gold = {}
    with open(SPIKE / "annotations.csv", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            gold[row["ref"]] = {
                **row,
                "unanimous": row["unanimous"].strip().lower() == "yes",
                "votes_for": as_int(row["votes_for"]),
                "votes_against": as_int(row["votes_against"]),
                "abstentions": as_int(row["abstentions"]),
                "not_voting": as_int(row["not_voting"]),
                "accepted": {row["theme"], *[t for t in row.get("secondary_themes", "").split("|") if t]},
            }
    return gold


def load_preds():
    preds = {}
    path = OUT / "predictions.jsonl"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = json.loads(line)
            preds[p["ref"]] = p
    return preds


def evaluate(split, gold, preds):
    rows = {ref: g for ref, g in gold.items() if g["split"] == split}
    lines, n_vote, n_theme, n_strict, n_quote, missing, secs = [], 0, 0, 0, 0, 0, []
    n_pred, n_sec, n_sec_ok, n_flag, n_wrong, n_caught, n_model = 0, 0, 0, 0, 0, 0, 0
    n_gold_sec, n_gold_sec_found = 0, 0
    for ref, g in rows.items():
        p = preds.get(ref)
        if p is None and preds and not any(r in preds for r in rows):
            continue  # this split was not run through the model
        if p is None:
            missing += 1
            lines.append(f"| {ref} | ❌ not found after segmentation | | | | | |")
            continue
        secs.append(p["seconds"])
        if not p.get("valid"):
            lines.append(f"| {ref} | ❌ invalid JSON | | | | | {p['seconds']} |")
            continue
        v, q = vote_ok(g, p), bool(p.get("quote_found"))
        strict = p["theme"] == g["theme"]
        t = p["theme"] in g["accepted"]
        n_pred += 1
        n_vote += v
        n_theme += t
        n_strict += strict
        n_model += p.get("model_theme") in g["accepted"]
        secs_pred = p.get("secondary_themes", [])
        n_sec += len(secs_pred)
        n_sec_ok += sum(x in g["accepted"] for x in secs_pred)
        gold_sec = g["accepted"] - {g["theme"]}
        n_gold_sec += len(gold_sec)
        n_gold_sec_found += len(gold_sec & ({p["theme"]} | set(secs_pred)))
        flagged = bool(p.get("needs_review"))
        n_flag += flagged
        if not t:
            n_wrong += 1
            n_caught += flagged
        n_quote += q
        if strict:
            expected_theme = ""
        elif t:
            expected_theme = f" (accepted alternative; main: {g['theme']})"
        else:
            expected_theme = f" (expected: {' or '.join(sorted(g['accepted']))})"
        lines.append(
            f"| {ref} | {'✅' if v else '❌'} {fmt_vote(p)} | {'✅' if t else '❌'} {p['theme']}"
            f" [{p.get('theme_source', '?')}]{expected_theme}"
            f"{' + ' + ', '.join(secs_pred) if secs_pred else ''} | {'; '.join(p.get('review_reasons', [])) if flagged else ''} | {'✅' if q else '❌'} "
            f"| {p.get('counts_source', '?')} | {p['seconds']} |"
        )
    total = max(n_pred + missing, 1)
    return {
        "run": n_pred + missing > 0,
        "secondary": (n_sec_ok / n_sec) if n_sec else None,
        "secondary_recall": (n_gold_sec_found / n_gold_sec) if n_gold_sec else None,
        "flagged": n_flag, "wrong": n_wrong, "caught": n_caught,
        "total": n_pred + missing, "votes": n_vote / total, "themes": n_theme / total, "strict": n_strict / total,
        "model": n_model / total,
        "quotes": n_quote, "missing": missing, "secs": secs, "lines": lines,
    }


def main():
    gold, preds = load_gold(), load_preds()
    results = {split: evaluate(split, gold, preds) for split in ("dev", "test")}

    report = ["# Feasibility test: results", ""]
    report += [
        "| Split | Deliberations | Correct votes | Main theme (accepted) | Main theme (strict) | Model alone (accepted) | Secondary themes right | Annotated secondary themes found | Flagged for review | Wrong themes caught by the flag | Vote sentence found | Not found after segmentation |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for split, r in results.items():
        if not r["run"]:
            report.append(f"| {split} | not run through the model this time | | | | | | | | | | |")
            continue
        sec = f"{r['secondary']:.0%}" if r["secondary"] is not None else "-"
        rec = f"{r['secondary_recall']:.0%}" if r["secondary_recall"] is not None else "-"
        report.append(
            f"| {split} | {r['total']} | {r['votes']:.0%} | {r['themes']:.0%} | {r['strict']:.0%} | {r['model']:.0%} | {sec} | {rec} "
            f"| {r['flagged']} | {r['caught']}/{r['wrong']} | {r['quotes']}/{r['total']} | {r['missing']} |"
        )
    test = results["test"]
    report += [
        "",
        f"Gates on **test**: votes {test['votes']:.0%} (gate {VOTE_GATE:.0%}) "
        f"{'✅' if test['votes'] >= VOTE_GATE else '❌'}, accepted themes {test['themes']:.0%} "
        f"(gate {THEME_GATE:.0%}) {'✅' if test['themes'] >= THEME_GATE else '❌'}",
    ]
    all_secs = results["dev"]["secs"] + test["secs"]
    if all_secs:
        report.append(f"Time per deliberation: median {statistics.median(all_secs):.0f} s, max {max(all_secs):.0f} s")
    unverified = sum(1 for g in gold.values() if g.get("verified", "").strip().lower() != "yes")
    if unverified:
        report.append(f"WARNING: {unverified} annotation(s) not yet checked by hand (column `verified`)")

    for split, r in results.items():
        if not r["run"]:
            continue
        report += [
            "",
            f"## Detail: {split}",
            "",
            "| Ref. | Vote | Theme [source] | Review reasons | Sentence | Counts source | Seconds |",
            "| --- | --- | --- | --- | --- | --- | --- |",
            *r["lines"],
        ]

    text = "\n".join(report) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as fh:
            fh.write(text)


if __name__ == "__main__":
    main()
