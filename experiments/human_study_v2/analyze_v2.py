#!/usr/bin/env python3
"""Human study v2: agreement of every GT with the human choices, bootstrap CI over participants, paired tests.

Rules fixed in ``PROTOCOL.md`` before the data. In short:
  - **filter**: the Google Form is shared with v1, only the payloads with ``study_version == "v2"`` and with
    the fingerprint ``triplets_hash`` of the analysed triplets count;
  - **exclusion**: out whoever gets more than ``--max-control-errors`` (0) controls wrong out of the 2 (v1: 1 out of 4); the trials
    of the practice session do not count; a repeated participant code counts once (the longest session);
  - **agreement** of a GT = share of the test RESPONSES (all the test triplets, the same denominators
    for all the GTs) in which the human choice coincides with the answer expected from the GT; 95% bootstrap CI over the
    PARTICIPANTS (the sampling unit: the responses of the same person are correlated), the same replicates for
    all the GTs, hence the differences between GTs are paired;
  - **primary tests**: for every stratum ``X_vs_Y`` (F_vs_S main, S_vs_maxabs) the share of the responses that sides
    with X within the stratum (X and Y give opposite answers there, hence agreement(X) - agreement(Y) = 2 share - 1), H0
    share = 0.5, two-sided p from the sign-flip permutation test per participant (``--n-perm``),
    fixed-sequence tests (F_vs_S, then F_vs_size, then S_vs_maxabs) at the calibrated threshold ``ALPHA_CALIBRATED``;
  - **secondary**: overall agreement of every GT and paired differences between all the pairs of GTs (bootstrap CI,
    P(diff <= 0), sign-flip p); sensitivity with the crossed bootstrap participants x triplets;
    majority per triplet and Fleiss' kappa like v1.

    experiments/human_study_v2/analyze_v2.py --responses-dir <dir with the JSON files of the page>
    experiments/human_study_v2/analyze_v2.py --form-csv <CSV export of the Google Form sheet>
    experiments/human_study_v2/analyze_v2.py --self-test          # simulated participants, no real data
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.stats import t as student_t

THIS_DIR = Path(__file__).resolve().parent
CHOICES = ("b", "c")
# Nominal threshold of every test of the sequence, CALIBRATED before the data (power_v2.py: the largest with empirical alpha
# <= 0.05 in all the conditions simulated under H0). Fixed in the protocol.
ALPHA_CALIBRATED = 0.04
STUDY_VERSION = "v2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--triplets", type=Path, default=THIS_DIR / "triplets.json")
    p.add_argument("--responses-dir", type=Path, default=None, help="one JSON per participant (payload of the page)")
    p.add_argument("--form-csv", type=Path, default=None, help="CSV export of the response sheet of the Google Form")
    p.add_argument("--out-dir", type=Path, default=None, help="default: <data dir>/analysis_v2")
    p.add_argument("--gts", default="", help="GTs to evaluate (default: all those of the triplets)")
    p.add_argument("--max-control-errors", type=int, default=0,
                   help="errors allowed on the controls: 0 out of 2 (v1: 1 out of 4)")
    p.add_argument("--alpha", type=float, default=ALPHA_CALIBRATED,
                   help="nominal threshold calibrated before the data (power_v2.md), for every test of the sequence")
    p.add_argument("--n-bootstrap", type=int, default=2000)
    p.add_argument("--n-perm", type=int, default=10000)
    p.add_argument("--min-votes", type=int, default=3, help="only for the majority (secondary, like v1)")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--self-test", action="store_true")
    p.add_argument("--sim-participants", type=int, default=40)
    p.add_argument("--sim-follow", default="all", help="GT followed by the simulated participants ('all' = SCENARIOS)")
    p.add_argument("--sim-accuracy", type=float, default=0.75)
    return p.parse_args()


# ----------------------------------------------------------------------------- reading

def load_triplets(path: Path) -> tuple[dict, dict]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return payload["meta"], {t["id"]: t for t in payload["triplets"]}


def _payloads_in(obj) -> list[dict]:
    if isinstance(obj, list):
        return [d for x in obj for d in _payloads_in(x)]
    if isinstance(obj, dict) and isinstance(obj.get("trials"), list):
        return [obj]
    return []


def load_responses_dir(d: Path) -> list[dict]:
    out = []
    for p in sorted(d.glob("*.json")):
        for doc in _payloads_in(json.loads(p.read_text(encoding="utf-8"))):
            doc["_source"] = p.name
            out.append(doc)
    if not out:
        raise SystemExit(f"[analyze-v2] no payload with 'trials' in {d}")
    return out


def load_form_csv(path: Path) -> list[dict]:
    """Every row of the sheet: the cell that is a JSON with ``trials`` is the payload (the "Paragraph" question)."""
    csv.field_size_limit(sys.maxsize)
    out = []
    with open(path, newline="", encoding="utf-8") as fh:
        for k, row in enumerate(csv.reader(fh)):
            for cell in row:
                cell = cell.strip()
                if not cell.startswith("{"):
                    continue
                try:
                    doc = json.loads(cell)
                except json.JSONDecodeError:
                    continue
                for d in _payloads_in(doc):
                    d["_source"] = f"{path.name}:riga{k + 1}"
                    out.append(d)
    if not out:
        raise SystemExit(f"[analyze-v2] no JSON payload in the CSV {path}")
    return out


def only_v2(docs: list[dict], meta: dict) -> tuple[list[dict], int, int]:
    """The Google Form is shared with v1: only the payloads with ``study_version == "v2"`` and made on the
    triplets of ``triplets.json`` (``triplets_hash``) are valid: a session on a regenerated set with different content
    would attribute the responses to the wrong triplets. (kept, n other versions, n other triplets)"""
    v2 = [d for d in docs if d.get("study_version") == STUDY_VERSION]
    keep = [d for d in v2 if d.get("triplets_hash") == meta.get("triplets_hash")]
    return keep, len(docs) - len(v2), len(v2) - len(keep)


def dedupe(docs: list[dict]) -> tuple[list[dict], int]:
    """A participant code counts once: the session with the most trials (then the first)."""
    best: dict[str, dict] = {}
    for d in docs:
        code = str(d.get("participant") or d["_source"])
        if code not in best or len(d["trials"]) > len(best[code]["trials"]):
            best[code] = d
    return list(best.values()), len(docs) - len(best)


# ---------------------------------------------------------------------------- exclusion

def screen(docs: list[dict], triplets: dict, max_errors: int) -> tuple[list[dict], list[dict]]:
    rows, kept = [], []
    for d in docs:
        n_c = ok_c = n_t = 0
        unknown = 0
        for tr in d["trials"]:
            t = triplets.get(tr.get("triplet_id"))
            if t is None:
                unknown += 1
                continue
            if t["kind"] == "control":
                n_c += 1
                ok_c += int(tr["choice"] == t["metrics"]["F"]["expected"])
            elif t["kind"] == "test":
                n_t += 1
        rts = [tr["rt_ms"] for tr in d["trials"] if "rt_ms" in tr]
        keep = n_c > 0 and (n_c - ok_c) <= max_errors and unknown == 0
        rows.append({"participant": d.get("participant", d["_source"]), "source": d["_source"], "n_test": n_t,
                     "n_control": n_c, "control_correct": ok_c, "unknown_triplets": unknown,
                     "median_rt_ms": float(np.median(rts)) if rts else math.nan, "kept": bool(keep)})
        if keep:
            kept.append(d)
    return kept, rows


# ------------------------------------------------------------------------------- analysis

class Votes:
    """Participants x test triplets matrices: ``seen``, ``chose_c``; ``hit(g)`` = choice = the one expected by the GT."""

    def __init__(self, docs: list[dict], triplets: dict):
        self.tids = sorted(t for t, v in triplets.items() if v["kind"] == "test")
        pos = {t: k for k, t in enumerate(self.tids)}
        self.seen = np.zeros((len(docs), len(self.tids)), dtype=bool)
        self.chose_c = np.zeros_like(self.seen)
        for i, d in enumerate(docs):
            for tr in d["trials"]:
                k = pos.get(tr["triplet_id"])
                if k is not None:
                    self.seen[i, k] = True
                    self.chose_c[i, k] = tr["choice"] == "c"
        self.triplets = triplets
        self.type = np.array([triplets[t]["disagreement_type"] for t in self.tids])

    def expected_c(self, g: str) -> np.ndarray:
        return np.array([self.triplets[t]["metrics"][g]["expected"] == "c" for t in self.tids])

    def hit(self, g: str) -> np.ndarray:
        return (self.seen & (self.chose_c == self.expected_c(g)[None])).astype(np.float64)


def weighted_rate(H: np.ndarray, S: np.ndarray, CP: np.ndarray, CT: np.ndarray | None) -> np.ndarray:
    """Share weighted by replicates: sum_pt cp ct H / sum_pt cp ct S; CP (R, P), CT (R, T) or None (weights 1)."""
    if CT is None:
        return (CP @ H.sum(1)) / (CP @ S.sum(1))
    return np.einsum("rp,pt,rt->r", CP, H, CT) / np.einsum("rp,pt,rt->r", CP, S, CT)


def boot_counts(n: int, reps: int, rng) -> np.ndarray:
    """(reps + 1, n) resampling multiplicities, row 0 = the point (all 1)."""
    return np.vstack([np.ones(n)] + [np.bincount(rng.integers(0, n, n), minlength=n) for _ in range(reps)])


def crossed_se(H: np.ndarray, S: np.ndarray, reps: int, rng) -> dict:
    """Standard error of the share sum H / sum S for a crossed design participants x triplets (H, S: (P, T)
    counts). V = V_P + V_T - V_0 (Owen 2007; Owen and Eckles 2012): V_P and V_T from the bootstraps over the participants
    only and over the triplets only, V_0 = q (1 - q) / n the binomial variance of the independent responses,
    which each of the two contains once and the sum would count twice (the "pigeonhole" bootstrap that resamples
    rows and columns together counts it twice and is conservative: empirical alpha 0.006-0.033 in power_v2.md).
    Never below the larger of the two separate bootstraps."""
    rows, cols = S.sum(1) > 0, S.sum(0) > 0          # only what has been seen is resampled
    H, S = H[rows][:, cols], S[rows][:, cols]
    P, T = H.shape
    q = H.sum() / S.sum()
    vp = float(np.var(weighted_rate(H, S, boot_counts(P, reps, rng)[1:], None), ddof=1))
    vt = float(np.var(weighted_rate(H.T, S.T, boot_counts(T, reps, rng)[1:], None), ddof=1))
    v0 = float(q * (1.0 - q) / S.sum())
    v = max(vp + vt - v0, vp, vt)
    df = satterthwaite(v, vp, vt, P, T)
    return {"se": math.sqrt(v), "df": df, "v_participants": vp, "v_triplets": vt, "v_iid": v0}


def satterthwaite(v: float, vp: float, vt: float, n_p: int, n_t: int) -> float:
    """Satterthwaite degrees of freedom of the variance V_P + V_T (- V_0): the p is read on a t, not on the
    normal, which with few participants is liberal (power_v2.md)."""
    den = vp ** 2 / max(n_p - 1, 1) + vt ** 2 / max(n_t - 1, 1)
    return float(max(v ** 2 / den, 2.0)) if den > 0 else float(max(n_p - 1, 2))


def sign_flip_p(d: np.ndarray, n: np.ndarray, reps: int, rng) -> float:
    """Two-sided p of sum_p d_p / sum_p n_p = 0 with sign flipping per participant."""
    obs = abs(d.sum())
    flips = rng.choice((-1.0, 1.0), size=(reps, len(d)))
    return float((1 + (np.abs(flips @ d) >= obs - 1e-12).sum()) / (1 + reps))


def gatekeep(order: list[str], p: dict, alpha: float) -> dict:
    """Fixed-sequence tests: every stratum, in the order of ``order``, is tested at the threshold ``alpha`` only
    if all the previous ones have rejected H0; it controls the overall error at ``alpha`` without splitting it."""
    out, open_gate = {}, True
    for key in order:
        rej = open_gate and p[key] <= alpha
        out[key] = {"p": p[key], "alpha": alpha, "tested": open_gate, "reject": rej}
        open_gate = rej
    return out


def ci(v: np.ndarray) -> tuple[float, float]:
    v = v[np.isfinite(v)]
    return (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) if v.size else (math.nan, math.nan)


def fleiss_kappa(cb: np.ndarray, cc: np.ndarray) -> float:
    n = cb + cc
    k = n >= 2
    if k.sum() < 2:
        return math.nan
    b, c, n = cb[k].astype(float), cc[k].astype(float), n[k].astype(float)
    p_bar = float(((b ** 2 + c ** 2 - n) / (n * (n - 1.0))).mean())
    pb = float(b.sum() / n.sum())
    pe = pb ** 2 + (1.0 - pb) ** 2
    return math.nan if math.isclose(pe, 1.0) else (p_bar - pe) / (1.0 - pe)


def analyse(docs: list[dict], triplets: dict, meta: dict, gts: list[str], args) -> dict:
    v = Votes(docs, triplets)
    rng = np.random.default_rng(args.seed)
    P, T = v.seen.shape
    CP = boot_counts(P, args.n_bootstrap, rng)
    CTx = boot_counts(T, args.n_bootstrap, rng)          # crossed bootstrap (sensitivity)
    S = v.seen.astype(np.float64)
    H = {g: v.hit(g) for g in gts}
    n_p = S.sum(1)
    res = {"n_participants": P, "n_test_triplets": T, "n_responses": int(S.sum()),
           "n_triplets_seen": int((S.sum(0) > 0).sum()), "responses_per_participant": float(n_p.mean()),
           "overall": [], "paired": [], "strata": []}
    rep = {g: weighted_rate(H[g], S, CP, None) for g in gts}
    repx = {g: weighted_rate(H[g], S, CP, CTx) for g in gts}
    for g in gts:
        lo, hi = ci(rep[g][1:])
        xlo, xhi = ci(repx[g][1:])
        res["overall"].append({"gt": g, "agreement": float(rep[g][0]), "ci_low": lo, "ci_high": hi,
                               "ci_low_crossed": xlo, "ci_high_crossed": xhi})
    for i, a in enumerate(gts):
        for b in gts[i + 1:]:
            dv = rep[a] - rep[b]
            lo, hi = ci(dv[1:])
            d = (H[a] - H[b]).sum(1)
            res["paired"].append({"a": a, "b": b, "diff": float(dv[0]), "ci_low": lo, "ci_high": hi,
                                  "p_boot_le0": float((dv[1:] <= 0).mean()),
                                  "p_signflip": sign_flip_p(d, n_p, args.n_perm, rng),
                                  "n_disagreeing_triplets": int((v.expected_c(a) != v.expected_c(b)).sum())})
    p_primary = {}
    for st in meta["strata"]:
        label, x, y = st["label"], st["x"], st["y"]
        m = v.type == label
        Sm = S[:, m]
        Hx, Hy = H[x][:, m] if x in H else v.hit(x)[:, m], H[y][:, m] if y in H else v.hit(y)[:, m]
        if not np.allclose(Hx + Hy, Sm):
            raise AssertionError(f"{label}: {x} and {y} are not opposite on all the triplets of the stratum")
        # PRIMARY: variance for the crossed design participants x triplets (crossed_se): the triplets are a
        # sample too, and resampling only the participants underestimates the variance (real alpha up to 0.20
        # with heterogeneity across triplets, power_v2.md).
        r = weighted_rate(Hx, Sm, CP, None)
        cx = crossed_se(Hx, Sm, args.n_bootstrap, rng)
        se, df = cx["se"], cx["df"]
        # degenerate standard error (a single participant, no variability): no test, p = 1
        z = (float(r[0]) - 0.5) / se if np.isfinite(se) and se > 0 else 0.0
        p = float(2.0 * student_t.sf(abs(z), df)) if np.isfinite(se) and se > 0 else 1.0
        p_primary[label] = p
        d = (Hx - Hy).sum(1)
        lo, hi = ci(r[1:])
        tq = float(student_t.ppf(0.975, df))
        xlo, xhi = max(float(r[0]) - tq * se, 0.0), min(float(r[0]) + tq * se, 1.0)
        rec = {"type": label, "x": x, "y": y, "share_with_x": float(r[0]), "ci_low_crossed": xlo,
               "ci_high_crossed": xhi, "se_crossed": se, "df_crossed": df, "z_crossed": z, "p_crossed": p,
               "var_components": {k: cx[k] for k in ("v_participants", "v_triplets", "v_iid")}, "ci_low": lo,
               "ci_high": hi, "diff_x_minus_y": float(2 * r[0] - 1),
               "p_signflip": sign_flip_p(d, Sm.sum(1), args.n_perm, rng), "n_responses": int(Sm.sum()),
               "n_participants": int((Sm.sum(1) > 0).sum()), "n_triplets_seen": int((Sm.sum(0) > 0).sum())}
        rec["others_share"] = {g: float((H[g][:, m].sum()) / max(Sm.sum(), 1)) for g in gts}
        res["strata"].append(rec)
    res["gate"] = gatekeep([st["label"] for st in meta["strata"]], p_primary, args.alpha)
    cb, cc = (S * (1 - v.chose_c)).sum(0), (S * v.chose_c).sum(0)
    usable = (cb + cc >= args.min_votes) & (cb != cc)
    maj_c = cc > cb
    res["majority"] = {"n_usable": int(usable.sum()), "min_votes": args.min_votes,
                       "agreement": {g: (float((v.expected_c(g)[usable] == maj_c[usable]).mean())
                                         if usable.any() else math.nan) for g in gts}}
    res["fleiss_kappa"] = fleiss_kappa(cb, cc)
    return res


# -------------------------------------------------------------------------------- outputs

def write_report(out_dir: Path, args, meta, screening, res, n_dup) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    hs = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "triplets": str(args.triplets),
          "triplets_meta": {k: meta.get(k) for k in ("generated_at", "seed", "gt_status", "types", "n_test")},
          "rules": {"max_control_errors": args.max_control_errors, "alpha": args.alpha,
                    "n_bootstrap": args.n_bootstrap, "n_perm": args.n_perm, "seed": args.seed},
          "duplicates_dropped": n_dup, "screening": screening, "result": res}
    (out_dir / "analysis_v2.json").write_text(json.dumps(hs, indent=1), encoding="utf-8")
    with open(out_dir / "agreement_v2.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(res["overall"][0]))
        w.writeheader()
        w.writerows(res["overall"])
    kept = sum(r["kept"] for r in screening)
    L = ["# Human study v2: agreement of the GTs with the human choices", "",
         f"Triplets: {meta.get('generated_at')}, status of the GTs: **{meta.get('gt_status')}**.",
         f"{kept} participants kept out of {len(screening)} (out: more than {args.max_control_errors} errors on the "
         f"controls; {n_dup} duplicate sessions discarded). {res['n_responses']} test responses, "
         f"{res['n_triplets_seen']} triplets seen out of {res['n_test_triplets']}.", "",
         "## Primary tests: within every stratum, share of the responses that sides with X", "",
         "PRIMARY: standard error for the crossed design participants x triplets (V_P + V_T - V_0, "
         "`crossed_se`), 95% CI and two-sided p on a t with Satterthwaite degrees of freedom; fixed-sequence tests "
         f"in the order of the table, each at the calibrated threshold {args.alpha:g}. Secondary: bootstrap CI over the "
         "participants only and sign-flip p per participant (they do not account for the variability across "
         "triplets).", "",
         "| stratum | share with X | crossed 95% CI | crossed p | tested | rejects H0 | agreement X - Y | "
         "participants CI | sign p | responses |",
         "|---|---:|---|---:|---|---|---:|---|---:|---:|"]
    for r in res["strata"]:
        h = res["gate"][r["type"]]
        L.append(f"| `{r['type']}` | {r['share_with_x']:.3f} | "
                 f"[{r['ci_low_crossed']:.3f}, {r['ci_high_crossed']:.3f}] | "
                 f"{r['p_crossed']:.4f} | {'si' if h['tested'] else 'no'} | {'si' if h['reject'] else 'no'} | "
                 f"{r['diff_x_minus_y']:+.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | {r['p_signflip']:.4f} | "
                 f"{r['n_responses']} |")
    L += ["", "## Overall agreement (all the test triplets)", "",
          "| GT | agreement | participants 95% CI | crossed CI (pigeonhole, conservative) |", "|---|---:|---|---|"]
    for r in sorted(res["overall"], key=lambda r: -r["agreement"]):
        L.append(f"| {r['gt']} | {r['agreement']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
                 f"[{r['ci_low_crossed']:.3f}, {r['ci_high_crossed']:.3f}] |")
    show = set(meta.get("principal_gts", [])) | {"EDM_s", "unified"}
    L += ["", "## Paired differences (secondary)", "",
          f"Between {', '.join(sorted(show))}; all the pairs in `analysis_v2.json`.", "",
          "| A | B | agreement A - B | 95% CI | P(diff <= 0) | sign p | triplets in disagreement |",
          "|---|---|---:|---|---:|---:|---:|"]
    for r in [r for r in res["paired"] if r["a"] in show and r["b"] in show]:
        L.append(f"| {r['a']} | {r['b']} | {r['diff']:+.3f} | [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}] | "
                 f"{r['p_boot_le0']:.3f} | {r['p_signflip']:.4f} | {r['n_disagreeing_triplets']} |")
    maj = res["majority"]
    L += ["", f"Majority per triplet (like v1, >= {maj['min_votes']} votes, no ties): "
          f"{maj['n_usable']} triplets; " + ", ".join(f"{g} {a:.3f}" for g, a in maj["agreement"].items()) + ".",
          f"Fleiss' kappa: {res['fleiss_kappa']:.3f}.", "", "## Participants", "",
          "| participant | test | correct controls | median RT (ms) | kept |", "|---|---:|---:|---:|---|"]
    for r in screening:
        L.append(f"| {r['participant']} | {r['n_test']} | {r['control_correct']}/{r['n_control']} | "
                 f"{r['median_rt_ms']:.0f} | {'si' if r['kept'] else 'NO'} |")
    md = out_dir / "analysis_v2.md"
    md.write_text("\n".join(L) + "\n", encoding="utf-8")
    return md


# ------------------------------------------------------------------- simulated participants

def simulate(triplets: dict, meta: dict, out_dir: Path, args) -> None:
    """Participants who follow ``--sim-follow`` with probability ``--sim-accuracy``; the last one answers at random and
    gets 2 controls wrong (must be excluded); the first appears twice (duplicate); a v1 payload and one
    on triplets with another fingerprint must be ignored. Same composition as the
    session of the page: the shares per stratum of the meta, 2 controls, 2 practice trials."""
    rng = np.random.default_rng(args.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    by_type = {}
    for t in triplets.values():
        by_type.setdefault((t["kind"], t["disagreement_type"]), []).append(t["id"])
    controls = by_type[("control", "unanime")]
    practice = by_type[("practice", "unanime")]
    for p in range(args.sim_participants):
        sloppy = p == args.sim_participants - 1
        trials = []
        for tid in rng.choice(practice, 2, replace=False):
            trials.append({"triplet_id": str(tid), "kind": "practice", "shown_left": "b",
                           "choice": triplets[tid]["metrics"]["F"]["expected"], "rt_ms": 5000})
        ids = [str(x) for ty, q in meta["session_quota"].items()
               for x in rng.choice(by_type[("test", ty)], q, replace=False)]
        ids += [str(x) for x in rng.choice(controls, 2, replace=False)]
        n_ctrl = 0
        for tid in rng.permutation(ids):
            t = triplets[tid]
            if t["kind"] == "control":
                n_ctrl += 1
                truth = t["metrics"]["F"]["expected"]
                ch = ("c" if truth == "b" else "b") if (sloppy and n_ctrl <= 2) else truth
            elif sloppy:
                ch = CHOICES[int(rng.integers(0, 2))]
            else:
                truth = t["metrics"][args.sim_follow]["expected"]
                ch = truth if rng.random() < args.sim_accuracy else ("c" if truth == "b" else "b")
            trials.append({"triplet_id": tid, "kind": t["kind"], "shown_left": "b", "choice": ch,
                           "rt_ms": int(rng.normal(9000, 2000))})
        doc = {"study_version": STUDY_VERSION, "triplets_hash": meta["triplets_hash"], "participant": f"PSIM{p:03d}",
               "trials": trials,
               "user_agent": "simulated"}
        (out_dir / f"PSIM{p:03d}.json").write_text(json.dumps(doc), encoding="utf-8")
        if p == 0:
            short = dict(doc, trials=trials[:10])
            (out_dir / "PSIM000_partial.json").write_text(json.dumps(short), encoding="utf-8")
            v1 = {"participant": "PV1", "trials": [{"triplet_id": "t0001", "choice": "b"}]}   # v1 payload
            (out_dir / "PV1.json").write_text(json.dumps(v1), encoding="utf-8")
            stale = dict(doc, participant="PSTALE", triplets_hash="0" * 16)          # regenerated triplets
            (out_dir / "PSTALE.json").write_text(json.dumps(stale), encoding="utf-8")


# Simulated behaviours and expectations per stratum: +1 = X wins with H0 rejected, -1 = Y wins, 0 = H0 NOT rejected
# (the stratum must not confuse that behaviour with its own contrast).
SCENARIOS = {
    "S": {"F_vs_S": -1, "S_vs_maxabs": +1, "F_vs_size": +1},
    "F": {"F_vs_S": +1, "S_vs_maxabs": 0, "F_vs_size": +1},
    "size_only": {"F_vs_S": +1, "S_vs_maxabs": 0, "F_vs_size": -1},
}


def run_scenario(args, meta, triplets, gts, follow: str, tmp: Path) -> tuple[list[str], dict]:
    d = tmp / f"responses_{follow}"
    args.sim_follow = follow
    simulate(triplets, meta, d, args)
    docs, n_other, n_stale = only_v2(load_responses_dir(d), meta)
    docs, n_dup = dedupe(docs)
    kept, screening = screen(docs, triplets, args.max_control_errors)
    res = analyse(kept, triplets, meta, gts, args)
    md = write_report(tmp / f"analysis_{follow}", args, meta, screening, res, n_dup)
    fail = []
    if (n_other, n_stale, n_dup) != (1, 1, 1):
        fail.append(f"expected discarded 1 v1, 1 on regenerated triplets, 1 duplicate: {n_other}, {n_stale}, {n_dup}")
    if len(kept) != args.sim_participants - 1:
        fail.append(f"expected {args.sim_participants - 1} kept, found {len(kept)}")
    for r in res["strata"]:
        want = SCENARIOS.get(follow, {}).get(r["type"])
        rej = res["gate"][r["type"]]["reject"]
        got = 0 if not rej else (1 if r["share_with_x"] > 0.5 else -1)
        if want is not None and got != want:
            fail.append(f"{r['type']}: expected {want:+d}, obtained {got:+d} (share {r['share_with_x']:.3f}, "
                        f"p {r['p_crossed']:.4f})")
        if not (r["ci_low_crossed"] <= r["share_with_x"] <= r["ci_high_crossed"]):
            fail.append(f"{r['type']}: estimate outside its own CI")
    return fail, {"md": md, "res": res}


def run_self_test(args, meta, triplets, gts) -> int:
    """For every behaviour of SCENARIOS (``--sim-follow`` chooses only one; ``all`` = all) the simulated
    participants must produce exactly the expected outcomes: in particular whoever follows F or the size alone must NOT
    produce an effect in ``S_vs_maxabs``."""
    follows = list(SCENARIOS) if args.sim_follow == "all" else [args.sim_follow]
    fails = 0
    with tempfile.TemporaryDirectory(prefix="hs2_selftest_") as tmp:
        for f in follows:
            fail, out = run_scenario(args, meta, triplets, gts, f, Path(tmp))
            rows = ", ".join(f"{r['type']} {r['share_with_x']:.3f} (p {r['p_crossed']:.4f})"
                             for r in out["res"]["strata"])
            print(f"[self-test] follows {f}: {rows}")
            for line in fail:
                print(f"[self-test] FAILED ({f}): {line}", file=sys.stderr)
            fails += bool(fail)
            if f == follows[-1]:
                print(out["md"].read_text(encoding="utf-8")[:3000])
    print(f"[self-test] {'OK' if not fails else 'FAILED'}: {len(follows)} behaviours, {args.sim_participants} "
          f"simulated each")
    return 1 if fails else 0


def main() -> int:
    args = parse_args()
    meta, triplets = load_triplets(args.triplets)
    gts = [g for g in args.gts.split(",") if g.strip()] or list(meta["gts"])
    if args.self_test:
        return run_self_test(args, meta, triplets, gts)
    if (args.responses_dir is None) == (args.form_csv is None):
        raise SystemExit("[analyze-v2] exactly one of --responses-dir and --form-csv is needed")
    docs = load_form_csv(args.form_csv) if args.form_csv else load_responses_dir(args.responses_dir)
    docs, n_other, n_stale = only_v2(docs, meta)
    docs, n_dup = dedupe(docs)
    kept, screening = screen(docs, triplets, args.max_control_errors)
    print(f"[analyze-v2] ignored: {n_other} payloads of other versions, {n_stale} on triplets different from "
          f"{args.triplets.name}; v2 sessions {len(docs)} (+{n_dup} duplicates), kept {len(kept)}", flush=True)
    if not kept:
        raise SystemExit("[analyze-v2] no participant passed the controls")
    res = analyse(kept, triplets, meta, gts, args)
    src = args.form_csv.parent if args.form_csv else args.responses_dir
    md = write_report(args.out_dir or (src / "analysis_v2"), args, meta, screening, res, n_dup)
    print(md.read_text(encoding="utf-8"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
