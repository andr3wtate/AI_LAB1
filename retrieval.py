"""Shared tokenization, flat and hierarchical chunking, and section ranking."""
from collections import defaultdict
from dataclasses import dataclass
import re


@dataclass
class Chunk:
    tokens: list[int]
    sections: list[str]


def tree(sections):
    children = defaultdict(list)
    for sid in sections:
        parent = sid.rsplit(".", 1)[0]
        if parent != "5" and parent not in sections:
            raise ValueError(f"Missing parent for {sid}")
        children[parent].append(sid)
    return dict(children)


def windows(length, size, overlap):
    if not 0 <= overlap < size:
        raise ValueError("Require 0 <= overlap < chunk size")
    for start in range(0, length, size - overlap):
        yield start, min(start + size, length)
        if start + size >= length:
            break


def chunk_documents(sections, encode, cfg):
    flat, spans, structured = [], [], []
    size, overlap = cfg["chunk_tokens"], cfg["overlap"]
    for sid, row in sections.items():
        body = encode(row["text"])
        heading = encode(f"{sid}. {row['title']}")
        start = len(flat)
        flat.extend(heading + body)
        spans.append((start, len(flat), sid))

        # Repeat the title path for each fragment within this section.
        path = [row["title"]]
        ancestor = sid.rsplit(".", 1)[0]
        while ancestor in sections:
            path.append(sections[ancestor]["title"])
            ancestor = ancestor.rsplit(".", 1)[0]
        header = encode(sid + ". " + " > ".join(reversed(path)))
        for a, b in windows(len(body), size - len(header), overlap):
            structured.append(Chunk(header + body[a:b], [sid]))

    baseline = []
    for a, b in windows(len(flat), size, overlap):
        # Half-open intervals: touching at a boundary is not an intersection.
        ids = [sid for start, end, sid in spans if start < b and end > a]
        baseline.append(Chunk(flat[a:b], ids))
    return {"baseline": baseline, "structure": structured}


def ranked(scores):
    # Stable ties preserve input (document) order.
    return sorted(scores, key=scores.get, reverse=True)


def lift(scores, children, query, cfg):
    top = set(ranked(scores)[:cfg["candidate_sections"]])
    explicit = set(re.findall(r"(?<![\d.])5(?:\.\d+)+(?!\d)", query))
    top -= explicit
    result = scores.copy()
    # Read only original scores. Never cascade a synthetic score up the tree.
    for parent, kids in children.items():
        if parent == "5":
            continue
        hits = [scores[k] for k in kids if k in top]
        if len(hits) < cfg["min_children"] or len(hits) / len(kids) < cfg["coverage"]:
            continue
        best = max(hits)
        bonus = best + cfg["parent_bonus"] * (sum(hits) - best)
        result[parent] = max(result[parent], bonus)
    return result


def score_sections(method, chunks, similarities, children, query, cfg):
    """Return chunk scores by section, direct section scores and final scores."""
    grouped = defaultdict(list)
    for chunk, score in zip(chunks, similarities, strict=True):
        for sid in chunk.sections:
            grouped[sid].append(float(score))
    if method == "baseline":
        scores = {sid: max(values) for sid, values in grouped.items()}
        return grouped, scores, scores
    if method != "structure":
        raise ValueError(method)
    scores = {}
    for sid, values in grouped.items():
        best = sorted(values, reverse=True)[:cfg["max_chunks"]]
        scores[sid] = sum(v * cfg["decay"] ** i for i, v in enumerate(best))
    return grouped, scores, lift(scores, children, query, cfg)
