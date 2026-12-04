"""Add dual fragment maps (Nov 20 vs Nov 29) and per-fragment usage across both runs.

maps  v1 (Nov 20, without source titles) and v2 (Nov 29, with source titles),
      each normalized to [0, 1]^2 using t-SNE on cosine distance
use   for each run and fragment: [times_handed, times_cited, cited_qids]
lib   every fragment's contributor, category, and first words, for the lookup
"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent / "writing-machines-rag"
DATA_PATH = HERE / "data.json"


def pca_init(vecs, dims=2):
    """Top principal components for deterministic t-SNE initialization."""
    centered = vecs - vecs.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:dims].T
    std = coords[:, 0].std() or 1.0
    return coords / std * 1e-4


def tsne_cosine(vecs, perplexity=15.0, n_iter=750):
    """Exact van der Maaten t-SNE on cosine distances in pure NumPy."""
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    unit = vecs / np.maximum(norms, 1e-12)
    dist = np.clip(1.0 - unit @ unit.T, 0.0, 2.0)
    n = dist.shape[0]
    p_cond = np.zeros((n, n), dtype=np.float64)
    target_h = np.log(perplexity)
    idx = np.arange(n)

    for i in range(n):
        lo, hi, beta = -1e4, 1e4, 1.0
        d_i = np.delete(dist[i], i)
        for _ in range(50):
            p = np.exp(-d_i * beta)
            s = p.sum()
            if s == 0:
                p = np.ones_like(d_i) / len(d_i)
                h = np.log(len(d_i))
            else:
                p = p / s
                h = -np.sum(p * np.log(np.maximum(p, 1e-12)))
            diff = h - target_h
            if abs(diff) < 1e-5:
                break
            if diff > 0:
                lo = beta
                beta = beta * 2.0 if hi == 1e4 else 0.5 * (beta + hi)
            else:
                hi = beta
                beta = beta * 0.5 if lo == -1e4 else 0.5 * (beta + lo)
        row = np.insert(p, i, 0.0)
        p_cond[i] = row

    p_mat = (p_cond + p_cond.T) / (2.0 * n)
    p_mat = np.maximum(p_mat, 1e-12)
    y = pca_init(unit, 2).astype(np.float64)
    dy = np.zeros_like(y)
    gains = np.ones_like(y)

    for it in range(n_iter):
        exag = 4.0 if it < 150 else 1.0
        mom = 0.5 if it < 250 else 0.8
        sq = np.sum((y[:, None, :] - y[None, :, :]) ** 2, axis=-1)
        inv = 1.0 / (1.0 + sq)
        inv[idx, idx] = 0.0
        q_mat = np.maximum(inv / np.sum(inv), 1e-12)
        pq = (p_mat * exag - q_mat) * inv
        grad = 4.0 * ((pq[:, :, None]) * (y[:, None, :] - y[None, :, :])).sum(axis=1)
        gains = np.where((grad > 0) != (dy > 0), gains + 0.2, gains * 0.8)
        gains = np.maximum(gains, 0.01)
        dy = mom * dy - 200.0 * gains * grad
        y += dy
        y -= y.mean(axis=0, keepdims=True)

    lo_xy, hi_xy = y.min(axis=0), y.max(axis=0)
    span = np.maximum(hi_xy - lo_xy, 1e-12)
    return (y - lo_xy) / span


def compute_usage(run_name, fr):
    path = REPO / "benchmark" / "results" / run_name / "answers.jsonl"
    ans = [a for a in map(json.loads, open(path, encoding="utf-8")) if a["condition"] == "retrieved"]
    use = {i: [0, 0, []] for i in fr}
    uncited_named = []
    contributors = sorted({r["entrant"] for r in fr.values() if r["entrant"]})
    for a in ans:
        for i in a["given"]:
            use[i][0] += 1
        for i in set(a["cited"]):
            if i in use:
                use[i][1] += 1
                use[i][2].append(a["qid"])
        if not a["cited"] and a["gold"]:
            names = [c for c in contributors if c.lower() in a["answer"].lower()]
            if a.get("entrant") and a["entrant"] not in names:
                names.append(a["entrant"])
            if names:
                uncited_named.append({"qid": a["qid"], "q": a["question"], "names": names})
    return {
        "use": {str(i): u for i, u in use.items()},
        "never_handed": sum(1 for u in use.values() if u[0] == 0),
        "never_cited": sum(1 for u in use.values() if u[1] == 0),
        "uncited_named": uncited_named,
        "qtext": {a["qid"]: a["question"] for a in ans},
    }


def first_words(t, n=150):
    t = " ".join(t.split())
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


d = json.loads(DATA_PATH.read_text(encoding="utf-8"))
fr = {r["id"]: r for r in map(json.loads, open(REPO / "data" / "fragments.jsonl", encoding="utf-8"))}
meta = json.loads((REPO / "indexes" / "meta.json").read_text(encoding="utf-8"))
vec = np.load(REPO / "indexes" / "vectors.npy")

map_v1 = json.loads((HERE / "map_v1.json").read_text(encoding="utf-8"))
xy_v2 = tsne_cosine(vec)
map_v2 = {str(i): [round(float(x), 4), round(float(y), 4)] for i, (x, y) in zip(meta["ids"], xy_v2)}

u1 = compute_usage("2026-11-20_0421", fr)
u2 = compute_usage("fixes4", fr)

d["maps"] = {"v1": map_v1, "v2": map_v2}
d["runs"]["v1"]["use"] = u1["use"]
d["runs"]["v1"]["uncited_named"] = u1["uncited_named"]
d["runs"]["v1"]["stats"]["never_handed"] = u1["never_handed"]
d["runs"]["v1"]["stats"]["never_cited"] = u1["never_cited"]
d["runs"]["v2"]["use"] = u2["use"]
d["runs"]["v2"]["uncited_named"] = u2["uncited_named"]
d["runs"]["v2"]["stats"]["never_handed"] = u2["never_handed"]
d["runs"]["v2"]["stats"]["never_cited"] = u2["never_cited"]
d["qtext"] = u2["qtext"]
d["lib"] = {str(i): [r["entrant"], r["category"], first_words(r["fragment"])] for i, r in fr.items()}

DATA_PATH.write_text(json.dumps(d, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
print("v1:", u1["never_handed"], "never handed,", u1["never_cited"], "never cited")
print("v2:", u2["never_handed"], "never handed,", u2["never_cited"], "never cited")
print("data.json size:", len(DATA_PATH.read_text(encoding="utf-8")) // 1024, "KB")
