"""Build indexes, compare both methods or search for a single question."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean

import numpy as np

from encoder import CACHE, Encoder
from retrieval import chunk_documents, ranked, score_sections, tree

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
TYPES = ("local", "hierarchical", "cross-reference")
METHODS = ("baseline", "structure")


def load_questions(sections, children):
    with (DATA / "questions.csv").open(encoding="utf-8", newline="") as stream:
        questions = list(csv.DictReader(stream))
    counts = Counter(q["type"] for q in questions)
    if set(counts) != set(TYPES) or min(counts.values()) < 10:
        raise ValueError(f"Invalid test set: {counts}")
    if len(set(q["id"] for q in questions)) != len(questions):
        raise ValueError("Duplicate question ID")
    for q in questions:
        gold = set(q["gold"].split("|"))
        if not gold <= sections.keys():
            raise ValueError(q)
        if q["type"] == "hierarchical" and not gold <= children.keys():
            raise ValueError(f"Expected a parent section: {q}")
        if q["type"] == "cross-reference":
            if not gold <= set(sections[q["source"]]["references"]):
                raise ValueError(f"Missing link: {q}")
    return questions


def metrics(gold, ranking):
    first = next((i for i, sid in enumerate(ranking[:10], 1) if sid in gold), None)
    return int(first is not None and first <= 5), 1 / first if first else 0.0


def index(method, chunks, encoder, rebuild):
    # A cached matrix is valid only for the same ordered tokens and encoder.
    key = sha256((ROOT / "encoder.py").read_bytes() + (ROOT / "settings.json").read_bytes())
    for chunk in chunks:
        key.update(json.dumps(chunk.tokens).encode())
    target = CACHE / f"{method}-{key.hexdigest()}.npy"
    if target.exists() and not rebuild:
        return np.load(target, allow_pickle=False)
    print(f"Indexing {method}: {len(chunks)} chunks", flush=True)
    matrix = np.stack([encoder.vector(c.tokens, "passage:") for c in chunks])
    np.save(target, matrix, allow_pickle=False)
    return matrix


def evaluate(questions, search):
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for q in questions:
        for method, ids in search(q["question"]).items():
            hit, rr = metrics(set(q["gold"].split("|")), ids)
            rows.append([q["id"], q["type"], method, q["gold"], hit, rr, *ids])
    with (RESULTS / "rankings.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(["id", "type", "method", "gold", "hit@5", "rr@10",
                         *(f"top{i}" for i in range(1, 11))])
        writer.writerows(rows)

    table = ["| Тип | N | Метод | Hit@5 | MRR@10 |", "|---|---:|---|---:|---:|"]
    for kind in ("all", *TYPES):
        for method in METHODS:
            selected = [r for r in rows if r[2] == method and (kind == "all" or r[1] == kind)]
            hit = mean(r[4] for r in selected)
            mrr = mean(r[5] for r in selected)
            table.append(f"| {kind} | {len(selected)} | {method} | {hit:.4f} | {mrr:.4f} |")
    report = "\n".join(table) + "\n"
    (RESULTS / "metrics.md").write_text(report, encoding="utf-8")
    print(report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--explain", help="Inspect scores for a test question ID, e.g. L08")
    mode.add_argument("--query", help="Run a single search without modifying the report")
    parser.add_argument("--rebuild", action="store_true", help="Recompute all passage embeddings")
    args = parser.parse_args()
    cfg = json.loads((ROOT / "settings.json").read_text(encoding="utf-8"))
    corpus = json.loads((DATA / "corpus.json").read_text(encoding="utf-8"))
    sections = {row["id"]: row for row in corpus["sections"]}
    children = tree(sections)
    encoder = Encoder(cfg)
    chunks = chunk_documents(sections, encoder.tokens, cfg)
    indexes = {m: index(m, chunks[m], encoder, args.rebuild) for m in METHODS}

    def search(query, explain=False):
        vector = encoder.vector(encoder.tokens(query), "query:")
        rankings = {}
        for m in METHODS:
            grouped, direct, final = score_sections(
                m, chunks[m], indexes[m] @ vector, children, query, cfg
            )
            ids = ranked(final)
            rankings[m] = ids[:10]
            if explain:
                print(f"\n{m}\nrank  section    chunks    best   direct    final")
                for i, sid in enumerate(ids, 1):
                    values = grouped[sid]
                    print(f"{i:4}  {sid:10} {len(values):5}  {max(values):7.4f}"
                          f"  {direct[sid]:7.4f}  {final[sid]:7.4f}  {sections[sid]['title']}")
        return rankings

    if args.explain:
        questions = {q["id"]: q for q in load_questions(sections, children)}
        if args.explain not in questions:
            parser.error(f"Unknown question ID: {args.explain}")
        row = questions[args.explain]
        print(row["question"], "Gold:", row["gold"])
        search(row["question"], explain=True)
    elif args.query:
        for method, ids in search(args.query).items():
            print(f"\n{method}")
            for i, sid in enumerate(ids, 1):
                print(f"{i:2}. {sid} {sections[sid]['title']}")
    else:
        evaluate(load_questions(sections, children), search)


if __name__ == "__main__":
    main()
