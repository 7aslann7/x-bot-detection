"""
Lightweight mention-graph utilities for the interactive CLI in main.py.
Only standard library dependencies are used to avoid extra installation steps.
"""

import re
from collections import defaultdict
from typing import Dict, Iterable, Set

MentionGraph = Dict[str, Set[str]]


def _normalize_handle(handle: str) -> str:
    """Normalize Twitter handles to a consistent lowercase form without '@'."""
    return handle.lower().lstrip("@").strip()


def _extract_mentions(text: str) -> Set[str]:
    """Extract unique mentions from a tweet-like string."""
    if not text:
        return set()
    pattern = r"@([A-Za-z0-9_]{1,50})"
    return {_normalize_handle(m) for m in re.findall(pattern, str(text))}


def build_mention_graph(collected_tweets: Dict[str, Iterable[str]]) -> MentionGraph:
    """
    Build a simple directed mention graph from collected tweets.
    - Nodes: authors + mentioned handles
    - Edges: author -> mentioned handle
    """
    adjacency: Dict[str, Set[str]] = defaultdict(set)

    for author, tweets in (collected_tweets or {}).items():
        author_norm = _normalize_handle(author)
        adjacency.setdefault(author_norm, set())

        for text in tweets or []:
            mentions = _extract_mentions(text)
            for mention in mentions:
                if mention == author_norm:
                    continue  # skip self loops
                adjacency[author_norm].add(mention)
                adjacency.setdefault(mention, set())  # ensure mentioned node exists

    return dict(adjacency)


def basic_metrics(G: MentionGraph) -> Dict[str, float]:
    """Return basic summary statistics for a mention graph."""
    if not G:
        return {
            "nodes": 0,
            "edges": 0,
            "density": 0.0,
            "isolated": 0,
            "top_senders": [],
        }

    nodes = set(G.keys())
    in_deg = defaultdict(int)
    out_deg = defaultdict(int)

    for src, targets in G.items():
        nodes.add(src)
        for tgt in targets:
            nodes.add(tgt)
            out_deg[src] += 1
            in_deg[tgt] += 1

    for n in nodes:
        out_deg.setdefault(n, 0)
        in_deg.setdefault(n, 0)

    edges = sum(out_deg.values())
    n_nodes = len(nodes)
    density = edges / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0.0
    isolated = [n for n in nodes if in_deg[n] == 0 and out_deg[n] == 0]

    top_senders = sorted(out_deg.items(), key=lambda kv: kv[1], reverse=True)
    top_senders = [f"{user} ({deg})" for user, deg in top_senders[:3] if deg > 0]

    return {
        "nodes": n_nodes,
        "edges": edges,
        "density": round(density, 4),
        "isolated": len(isolated),
        "top_senders": top_senders,
    }


def remove_flagged_bots(G: MentionGraph, flagged_bots: Iterable[str]) -> MentionGraph:
    """Return a copy of the graph without nodes (and edges) belonging to flagged bots."""
    flagged = {_normalize_handle(u) for u in (flagged_bots or [])}
    cleaned: Dict[str, Set[str]] = defaultdict(set)

    for src, targets in (G or {}).items():
        if src in flagged:
            continue
        filtered_targets = {t for t in targets if t not in flagged}
        cleaned[src] = filtered_targets

        # Preserve mentioned-only nodes if they remain after filtering
        for tgt in filtered_targets:
            cleaned.setdefault(tgt, set())

    return dict(cleaned)
