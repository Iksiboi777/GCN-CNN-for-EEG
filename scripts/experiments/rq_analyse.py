"""Apply checkpoint rules post hoc to the RQ grid and decide RQ-002 / RQ-005.

Reads the per-fold histories written by ``rq_grid.py`` and writes AGGREGATES ONLY
(no per-subject rows, no subject ids) to ``research/logs/experiments/``. The
decision rules are the ones fixed in
``research/logs/experiments/INQ-001-rq-grid-preregistration_2026-09-15.md``.

    python scripts/experiments/rq_analyse.py [--root DIR]

Cells with fewer than 3 complete seeds are analysed but every decision is marked
PRELIMINARY.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rq_grid import ARCHS, DEFAULT_ROOT, EPOCHS, N_SUBJECTS, NORMS, REPO, SEEDS, fold_dir  # noqa: E402

RULES = ["terminal", "best_val_acc", "best_val_loss", "es20_val_acc", "oracle"]
CLEAN = ["terminal", "best_val_acc", "best_val_loss"]
OUT_DIR = REPO / "research" / "logs" / "experiments"
ARM_LABEL = {"train_only": "training-subject statistics",
             "full_session": "full-session per-subject (transductive-normalised, offline)",
             "causal": "causal running statistics"}


CRITERION_RULE = {"accuracy": "best_val_acc", "loss": "best_val_loss"}


def engine_rule_matches(sel: dict[str, int], acc_by_rule: dict[str, float], f: dict) -> bool:
    """QC: the engine's reported score equals the rule its own selection_criterion names.

    A fold file with no recorded criterion (written before 2026-09-18) fails the check
    instead of being assumed to be accuracy-selected.
    """
    rule = CRITERION_RULE.get(f.get("selection_criterion"))
    return (rule is not None and abs(acc_by_rule[rule] - f["acc"]) < 1e-6
            and sel[rule] + 1 == f["best_epoch"] and not f["leaky_selection"])


def select(hist: dict) -> dict[str, int]:
    """0-based epoch chosen by each rule from one fold's trajectory."""
    va, vl, ho = map(np.asarray, (hist["val_acc"], hist["val_loss"], hist["heldout_acc"]))
    best, be, counter = 0.0, 0, 0  # mirrors engine.save_checkpoint + patience=20
    for e, v in enumerate(va):
        if v > best:
            best, be, counter = v, e, 0
        else:
            counter += 1
        if counter >= 20:
            break
    return {"terminal": len(va) - 1, "best_val_acc": int(np.argmax(va)),
            "best_val_loss": int(np.argmin(vl)), "es20_val_acc": be,
            "oracle": int(np.argmax(ho))}


def load(root: Path):
    """acc[a][n][seed] -> (15, rules) array, NaN where a fold is missing; plus session and QC data."""
    acc, sess, qc, chance, epochs = {}, {}, [], [], {r: [] for r in RULES}
    for a in ARCHS:
        for n in NORMS:
            for s in SEEDS:
                A = np.full((N_SUBJECTS, len(RULES)), np.nan)
                S = np.full((N_SUBJECTS, len(RULES), 3), np.nan)
                for k in range(1, N_SUBJECTS + 1):
                    d = fold_dir(root, a, n, s, k)
                    hp, fp = d / "training_history.npy", d / f"final_test_preds_sub{k}.npy"
                    if not (hp.exists() and fp.exists()):
                        continue
                    h = np.load(hp, allow_pickle=True).item()
                    f = np.load(fp, allow_pickle=True).item()
                    if len(h.get("heldout_acc", [])) != EPOCHS:
                        continue
                    sel = select(h)
                    for j, r in enumerate(RULES):
                        A[k - 1, j] = h["heldout_acc"][sel[r]]
                        for g in (1, 2, 3):
                            S[k - 1, j, g - 1] = h["heldout_acc_by_group"][g][sel[r]]
                        epochs[r].append(sel[r] + 1)
                    qc.append(engine_rule_matches(sel, dict(zip(RULES, A[k - 1])), f))
                    t = np.asarray(f["true"])
                    chance.append(100.0 * np.bincount(t).max() / len(t))
                acc.setdefault(a, {}).setdefault(n, {})[s] = A
                sess.setdefault(a, {}).setdefault(n, {})[s] = S
    return acc, sess, qc, chance, epochs


def complete_seeds(acc, a, n):
    return [s for s in SEEDS if not np.isnan(acc[a][n][s]).any()]


def subject_means(acc, a, n, seeds):
    """(15, rules): each subject's accuracy averaged over seeds."""
    return np.mean([acc[a][n][s] for s in seeds], axis=0)


def rq002(M):
    """M[a] = (15, rules) subject-means under train_only. Returns the pre-registered quantities."""
    m = {a: M[a].mean(axis=0) for a in M}
    ri = {r: RULES.index(r) for r in RULES}
    rng = {r: max(m[a][ri[r]] for a in M) - min(m[a][ri[r]] for a in M) for r in CLEAN}
    r_star = max(CLEAN, key=lambda r: np.mean([m[a][ri[r]] for a in M]))
    best_clean = {a: max(m[a][ri[r]] for r in CLEAN) for a in M}
    gap = {a: m[a][ri["oracle"]] - best_clean[a] for a in M}
    clean_range = {a: max(m[a][ri[r]] for r in CLEAN) - min(m[a][ri[r]] for r in CLEAN) for a in M}
    R = rng[r_star]
    i_holds = all(gap[a] >= R for a in M)
    ii_holds = all(clean_range[a] < 0.5 * R for a in M)
    ii_prompt = all(clean_range[a] < 0.5 * gap[a] for a in M)
    return {"arch_range_by_rule": rng, "r_star": r_star, "arch_range_r_star": R, "oracle_gap": gap,
            "clean_rule_range": clean_range, "i_holds": i_holds, "ii_holds_rqs": ii_holds,
            "ii_holds_prompt": ii_prompt,
            "disconfirmed_rqs": (not i_holds) or any(clean_range[a] >= R for a in M),
            "killed_by_experiment_rqs": (not i_holds) and (not ii_holds),
            "survives_prompt": i_holds and ii_prompt}


def rq005(Mn, rule="best_val_acc"):
    """Mn[n][a] = (15, rules) subject-means. Ratio per architecture under one rule."""
    j = RULES.index(rule)
    out = {}
    for a in ARCHS:
        tr, fs, ca = (Mn[n][a][:, j].mean() for n in ("train_only", "full_session", "causal"))
        den = fs - tr
        out[a] = {"train_only": tr, "full_session": fs, "causal": ca, "full_session_gain": den,
                  "causal_gain": ca - tr, "ratio": (ca - tr) / den if den > 0 else None}
    ratios = [out[a]["ratio"] for a in ARCHS]
    return {"per_arch": out,
            "supported": all(r is not None and r >= 0.5 for r in ratios),
            "disconfirmed": all(r is not None and r < 0.25 for r in ratios),
            "premise_missing_for": [a for a in ARCHS if out[a]["ratio"] is None]}


def bootstrap(Mn, B=2000, seed=0):
    """Subject bootstrap (same resample for every cell) of the threshold margins."""
    g = np.random.default_rng(seed)
    point = rq002({a: Mn["train_only"][a] for a in ARCHS})
    r_star = point["r_star"]
    draws = {"rq002_gap_minus_range": {a: [] for a in ARCHS},
             "rq002_cleanrange_minus_half_range": {a: [] for a in ARCHS},
             "rq002_cleanrange_minus_half_gap": {a: [] for a in ARCHS},
             "rq005_ratio": {a: [] for a in ARCHS}}
    for _ in range(B):
        idx = g.integers(0, N_SUBJECTS, N_SUBJECTS)
        sub = {n: {a: Mn[n][a][idx] for a in ARCHS} for n in NORMS}
        q = rq002(sub["train_only"])
        R = q["arch_range_by_rule"][r_star]  # r* fixed at its point estimate
        q5 = rq005(sub)
        for a in ARCHS:
            draws["rq002_gap_minus_range"][a].append(q["oracle_gap"][a] - R)
            draws["rq002_cleanrange_minus_half_range"][a].append(q["clean_rule_range"][a] - 0.5 * R)
            draws["rq002_cleanrange_minus_half_gap"][a].append(
                q["clean_rule_range"][a] - 0.5 * q["oracle_gap"][a])
            r = q5["per_arch"][a]["ratio"]
            draws["rq005_ratio"][a].append(np.nan if r is None else r)
    ci = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5)),  # noqa: E731
                    int(np.isnan(v).sum())]
    return {k: {a: ci(np.asarray(v[a], dtype=float)) for a in ARCHS} for k, v in draws.items()}


def _json(o):
    return bool(o) if isinstance(o, np.bool_) else float(o)


def f2(x):
    return "n/a" if x is None else f"{x:.2f}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default=str(DEFAULT_ROOT))
    p.add_argument("--out", default=str(OUT_DIR))
    args = p.parse_args()
    out = Path(args.out)
    acc, sess, qc, chance, epochs = load(Path(args.root))

    seeds_ok = {(a, n): complete_seeds(acc, a, n) for a in ARCHS for n in NORMS}
    usable = min(len(v) for v in seeds_ok.values())
    common = [s for s in SEEDS if all(s in v for v in seeds_ok.values())]
    status = "FINAL (3 seeds)" if len(common) == 3 else f"PRELIMINARY ({len(common)} of 3 seeds)"
    res = {"generated": time.strftime("%Y-%m-%d %H:%M"), "status": status,
           "seeds_used": common, "grouping": "LOSO, held-out subject = test fold; 2 training "
           "subjects per fold for validation", "n_subjects": N_SUBJECTS,
           "qc_engine_score_equals_selected_rule": f"{sum(qc)}/{len(qc)}",
           "chance_majority_class_pct": {"mean": float(np.mean(chance)) if chance else None,
                                         "max": float(np.max(chance)) if chance else None},
           "selected_epoch_median": {r: float(np.median(v)) if v else None
                                     for r, v in epochs.items()}}
    lines = [f"# INQ-001 RQ grid - results ({status})", "",
             f"Generated {res['generated']} by `scripts/experiments/rq_analyse.py`. Aggregates only.",
             f"Seeds used: {common}. QC (engine score == the rule its selection_criterion names): {res['qc_engine_score_equals_selected_rule']}.",
             ""]
    if not common:
        out.mkdir(parents=True, exist_ok=True)
        (out / "INQ-001-rq-grid-results.json").write_text(json.dumps(res, indent=1))
        print(f"no complete seed across all 9 cells yet; {len(qc)} folds loaded")
        return

    Mn = {n: {a: subject_means(acc, a, n, common) for a in ARCHS} for n in NORMS}
    table = {}
    lines += ["## Held-out accuracy (%) by checkpoint rule", "",
              "Mean over subjects and seeds; +/- is SD across the 15 held-out subjects (each "
              "averaged over seeds). `oracle` reads the held-out labels: a labelled diagnostic of "
              "the leak's size, never a result. All numbers offline (LDS-smoothed DE, centred "
              "rolling variance).", "",
              "| Architecture | Normalisation | " + " | ".join(RULES) + " |",
              "|---|---|" + "---:|" * len(RULES)]
    for n in NORMS:
        for a in ARCHS:
            M = Mn[n][a]
            mu, sd = M.mean(axis=0), M.std(axis=0, ddof=1)
            seed_means = np.array([acc[a][n][s].mean(axis=0) for s in common])
            table[f"{a}|{n}"] = {r: {"mean": float(mu[j]), "sd_subjects": float(sd[j]),
                                     "sd_seeds": float(seed_means[:, j].std(ddof=1)) if len(common) > 1 else None,
                                     "per_session_mean": [float(np.mean([sess[a][n][s][:, j, g] for s in common]))
                                                          for g in range(3)]}
                                 for j, r in enumerate(RULES)}
            lines.append(f"| {a} | {ARM_LABEL[n]} | " + " | ".join(
                f"{mu[j]:.2f} +/- {sd[j]:.2f}" for j in range(len(RULES))) + " |")
    res["accuracy"] = table

    lines += ["", "## Per-session held-out accuracy (%), best-val-acc rule", "",
              "| Architecture | Normalisation | session 1 | session 2 | session 3 |", "|---|---|---:|---:|---:|"]
    for n in NORMS:
        for a in ARCHS:
            ps = table[f"{a}|{n}"]["best_val_acc"]["per_session_mean"]
            lines.append(f"| {a} | {ARM_LABEL[n]} | " + " | ".join(f"{v:.2f}" for v in ps) + " |")

    q2 = rq002({a: Mn["train_only"][a] for a in ARCHS})
    q5 = rq005(Mn)
    q5_sens = {r: rq005(Mn, r) for r in CLEAN}
    boot = bootstrap(Mn)
    res.update({"rq002": q2, "rq005": q5, "rq005_rule_sensitivity": q5_sens, "bootstrap_95ci": boot})

    R = q2["arch_range_r_star"]
    lines += ["", "## RQ-002 (training-subject normalisation)", "",
              f"Best clean rule on average r* = `{q2['r_star']}`; architecture range under r* = {R:.2f} "
              f"(under each clean rule: " + ", ".join(f"{r} {v:.2f}" for r, v in q2['arch_range_by_rule'].items()) + ").", "",
              "| Architecture | oracle gap | (i) gap >= range | clean-rule range | (ii) < 0.5 x range | (ii') < 0.5 x gap | 95% CI gap - range |",
              "|---|---:|---|---:|---|---|---|"]
    for a in ARCHS:
        g, c = q2["oracle_gap"][a], q2["clean_rule_range"][a]
        lo, hi, _ = boot["rq002_gap_minus_range"][a]
        lines.append(f"| {a} | {g:.2f} | {g >= R} | {c:.2f} | {c < 0.5 * R} | {c < 0.5 * g} | [{lo:.2f}, {hi:.2f}] |")
    lines += ["", f"- rqs.json prediction supported ((i) and (ii) for every architecture): "
              f"**{q2['i_holds'] and q2['ii_holds_rqs']}**",
              f"- rqs.json disconfirming met ((i) fails or a clean-rule range >= range): **{q2['disconfirmed_rqs']}**",
              f"- rqs.json kill_criterion met by the experiment ((i) and (ii) both fail): **{q2['killed_by_experiment_rqs']}**",
              f"- Prompt wording (survives iff (i) and (ii')): **{q2['survives_prompt']}**"]

    lines += ["", "## RQ-005 (best-val-acc rule)", "",
              "| Architecture | training-only | full-session (transductive-normalised, offline) | causal | ratio | 95% CI ratio |",
              "|---|---:|---:|---:|---:|---|"]
    for a in ARCHS:
        d = q5["per_arch"][a]
        lo, hi, nn = boot["rq005_ratio"][a]
        lines.append(f"| {a} | {d['train_only']:.2f} | {d['full_session']:.2f} | {d['causal']:.2f} | "
                     f"{f2(d['ratio'])} | [{lo:.2f}, {hi:.2f}]" + (f" ({nn} undefined draws)" if nn else "") + " |")
    lines += ["", f"- Supported (ratio >= 0.5 for every architecture): **{q5['supported']}**",
              f"- Disconfirmed (ratio < 0.25 for every architecture): **{q5['disconfirmed']}**",
              f"- Full-session gain absent (ratio undefined) for: {q5['premise_missing_for'] or 'none'}",
              "- Rule sensitivity: " + "; ".join(
                  f"{r}: " + ", ".join(f"{a} {f2(q5_sens[r]['per_arch'][a]['ratio'])}" for a in ARCHS)
                  for r in CLEAN)]

    inductive_range = q2["arch_range_by_rule"]["best_val_acc"]
    proxy = {a: q5["per_arch"][a]["full_session_gain"] for a in ARCHS}
    res["rq004"] = {"inductive_arch_range_best_val_acc_train_only": inductive_range,
                    "transductive_arm": "not run - no model in this repo has a target-data component",
                    "exploratory_proxy_full_session_minus_train_only": proxy}
    lines += ["", "## RQ-004", "",
              f"Inductive architecture range (training-subject normalisation, best-val-acc rule): {inductive_range:.2f}.",
              "The transductive arm was not run: no model here has a target-data component (see pre-registration).",
              "Exploratory only, not the pre-registered test: normalising the held-out subject with its own "
              "full-session statistics is itself unlabelled target access; its gain per architecture is " +
              ", ".join(f"{a} {proxy[a]:.2f}" for a in ARCHS) + "."]

    lines += ["", "## Chance and selected epochs", "",
              f"Majority-class share of held-out windows: mean {res['chance_majority_class_pct']['mean']:.2f}%, "
              f"max {res['chance_majority_class_pct']['max']:.2f}% (class-prior chance, not a permutation distribution).",
              "Median selected epoch: " + ", ".join(f"{r} {v:.0f}" for r, v in res["selected_epoch_median"].items()) + "."]

    out.mkdir(parents=True, exist_ok=True)
    (out / "INQ-001-rq-grid-results.json").write_text(json.dumps(res, indent=1, default=_json))
    (out / "INQ-001-rq-grid-results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
