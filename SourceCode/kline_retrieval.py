"""K-line pattern retrieval on the anonymous library (course deliverable module).

Loads ``Kline_history.npz`` -- 200,000 windows of 10 sessions x 6 channels, quantile-coded into
five bins -- and retrieves the nearest neighbours of typical query shapes. Distances are
implemented here rather than imported:

  * **Euclidean (coarse screen)** on the flattened 60-dim code vector, over the whole library;
  * **multivariate DTW (fine ranking)** on the shortlist, with the local cost being the squared
    distance summed over the six channels and a Sakoe-Chiba band to keep the warping sane.

Self-matches are always excluded (the query window's own index), and the top-K neighbour indices
and distances are written out together with a comparison figure.

Compliance boundary
-------------------
The library carries no stock identifier, no date and no next-day label -- only ``channel_names``,
``n_bins`` and ``window_length``. This module therefore does **not** report any "neighbour up
rate": that number would be fabricated. What it does support is the legitimate question of
whether a panel stock-day can be *identified* inside the library, and
``experiments/kline_match_audit.py`` answers it quantitatively: with five bins per channel a
panel day matches ~37 candidate windows on average (a permutation control gives ~5.3), and only
~3% of query rows have a unique candidate. The quantisation that makes the library anonymous
also makes individual identification impossible, so the library is used for pattern study and
report exhibits, not as a prediction feature.

Run: python -B SourceCode/kline_retrieval.py
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TOPK_COARSE = 200
TOPK_REPORT = 10
BAND = 2


def euclidean(a: np.ndarray, b: np.ndarray) -> float:
    """Plain Euclidean distance between two flattened code vectors."""
    return float(np.sqrt(((a - b) ** 2).sum()))


def dtw_multivariate(a: np.ndarray, b: np.ndarray, band: int = BAND) -> float:
    """Multivariate DTW with squared per-channel cost and a Sakoe-Chiba band.

    ``a``, ``b`` are (T, C). Returns the normalised warping cost per step so that windows of
    different lengths stay comparable.
    """
    n, m = len(a), len(b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0.0
    for i in range(1, n + 1):
        lo = max(1, i - band)
        hi = min(m, i + band)
        for j in range(lo, hi + 1):
            local = float(((a[i - 1] - b[j - 1]) ** 2).sum())
            cost[i, j] = local + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
    path_length = n + m
    return float(cost[n, m] / path_length)


def pick_queries(library: np.ndarray, channels: list[str]) -> list[dict]:
    """Select three interpretable query shapes from the library itself."""
    ret = library[:, :, channels.index("return")].astype(np.float64)
    amplitude = library[:, :, channels.index("amplitude")].astype(np.float64)
    net = ret[:, -1] - ret[:, 0]

    upward = int(np.argmax(net + 0.5 * ret[:, -3:].mean(axis=1)))
    reversal = int(np.argmax(ret[:, :5].mean(axis=1) - ret[:, 5:].mean(axis=1)))
    choppy = int(np.argmax(amplitude.std(axis=1) + np.abs(np.diff(ret, axis=1)).sum(axis=1)))
    return [{"name": "sustained advance", "index": upward},
            {"name": "dip then rebound", "index": reversal},
            {"name": "high-amplitude chop", "index": choppy}]


def retrieve(library: np.ndarray, query_index: int, topk_coarse: int = TOPK_COARSE,
             topk_report: int = TOPK_REPORT) -> list[dict]:
    """Coarse Euclidean screen over the whole library, then DTW fine ranking."""
    flat = library.reshape(len(library), -1).astype(np.float32)
    query = flat[query_index]
    distances = np.sqrt(((flat - query) ** 2).sum(axis=1))
    distances[query_index] = np.inf  # never return the query itself
    shortlist = np.argsort(distances)[:topk_coarse]
    fine = [{"index": int(i), "euclidean": float(distances[i]),
             "dtw": dtw_multivariate(library[query_index].astype(np.float64),
                                     library[i].astype(np.float64))}
            for i in shortlist]
    fine.sort(key=lambda row: row["dtw"])
    return fine[:topk_report]


def plot(queries: list[dict], results: dict[str, list[dict]], library: np.ndarray,
         channels: list[str], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    neighbours = 3
    figure, axes = plt.subplots(len(queries), 1 + neighbours,
                                figsize=(3.0 * (1 + neighbours), 2.4 * len(queries)),
                                squeeze=False)
    for row, query in enumerate(queries):
        panels = [("query #%d\n%s" % (query["index"], query["name"]), query["index"], None)]
        for rank, hit in enumerate(results[query["name"]][:neighbours], start=1):
            panels.append((f"neighbour {rank}\n#{hit['index']} DTW={hit['dtw']:.2f}",
                          hit["index"], hit["euclidean"]))
        for col, (title, index, distance) in enumerate(panels):
            axis = axes[row][col]
            for channel_id, name in enumerate(channels):
                series = library[index][:, channel_id].astype(np.float64)
                axis.plot(range(1, len(series) + 1), series + channel_id * 5.0, linewidth=1.0,
                          label=name if (row == 0 and col == 0) else None)
            axis.set_title(title, fontsize=8)
            axis.set_yticks([])
            axis.set_xticks([1, 5, 10])
            axis.tick_params(labelsize=7)
            if distance is not None:
                axis.set_xlabel(f"euclidean={distance:.2f}", fontsize=7)
    axes[0][0].legend(fontsize=6, loc="upper left", ncol=2)
    figure.suptitle("K-line retrieval: query vs top-3 multivariate-DTW neighbours "
                    "(channels offset vertically by 5 code units)", fontsize=10)
    figure.tight_layout(rect=(0, 0, 1, 0.97))
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"saved figure: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=ROOT / "Kline_history.npz")
    parser.add_argument("--figure", type=Path, default=ROOT / "Results" / "kline_retrieval.png")
    parser.add_argument("--output", type=Path, default=ROOT / "Results" / "kline_retrieval.json")
    args = parser.parse_args()

    store = np.load(args.library, allow_pickle=True)
    library = store["library_x"]
    channels = [str(x) for x in store["channel_names"]]
    print(f"library: {library.shape}  channels={channels}  bins={int(store['n_bins'])}")

    queries = pick_queries(library, channels)
    results = {query["name"]: retrieve(library, query["index"]) for query in queries}

    for query in queries:
        hits = results[query["name"]]
        print(f"\nquery #{query['index']} ({query['name']}): top-{len(hits)} by multivariate DTW")
        for rank, hit in enumerate(hits[:5], start=1):
            print(f"  {rank}. index={hit['index']:>6d}  DTW={hit['dtw']:.3f}  "
                  f"euclidean={hit['euclidean']:.3f}")

    plot(queries, results, library, channels, args.figure)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({
        "library_shape": list(library.shape), "channels": channels,
        "n_bins": int(store["n_bins"]), "window_length": int(store["window_length"]),
        "coarse_screen": TOPK_COARSE, "dtw_band": BAND,
        "queries": [{"name": q["name"], "index": q["index"],
                     "neighbours": results[q["name"]]} for q in queries],
        "compliance": "the library has no stock/date/label mapping, so no neighbour up-rate is "
                      "reported; see experiments/kline_match_audit.py for the identification "
                      "limit (~37 candidate windows per panel day)."}, indent=1), encoding="utf-8")
    print(f"saved results: {args.output}")


if __name__ == "__main__":
    main()
