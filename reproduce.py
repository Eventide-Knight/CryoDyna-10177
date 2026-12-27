"""Recalculate published statistics from the bundled, de-identified measurements."""

import argparse
import csv
import hashlib
import io
import json
import math
import statistics as stats
import sys
from collections import Counter, defaultdict
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SIZES = {
    "fsc": 512, "motion": 30, "chains": 27, "density": 3, "backmap": 10,
    "stereo": 4428, "pairs": 9073, "frames": 12, "reference": 1,
    "scores": 318, "components": 2544, "rescore": 21, "hbonds": 50,
    "box2": 744, "poses": 66, "overlay": 50, "boundary": 4,
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load():
    result = {}
    for name, size in SIZES.items():
        path = ROOT / "data" / (name + ".csv")
        require(path.resolve() == path, f"Unexpected link: {name}")
        table = list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))
        require(len(table) == size, f"Row count mismatch: {name}")
        result[name] = table
    return result


def groups(rows, key):
    ans = defaultdict(list)
    for row in rows:
        ans[row[key]].append(row)
    return ans


def ranks(xs):
    # Tied observations receive the mean of their one-based positions.
    positions = defaultdict(list)
    for i, x in enumerate(sorted(xs), 1):
        positions[x].append(i)
    mean = {x: stats.mean(pos) for x, pos in positions.items()}
    return [mean[x] for x in xs]


def corr(x, y):
    require(len(x) == len(y) and len(x) > 1, "Insufficient paired scores")
    return round(stats.correlation(x, y), 4)


def track_a(d):
    ans = {}
    for name, rows in groups(d["fsc"], "frame").items():
        points = sorted((float(r["frequency_inv_A"]), float(r["fsc"])) for r in rows)
        require(len(points) == 128, "Incomplete FSC curve")
        for level in (0.143, 0.5):
            down = [x + (u - x) * (level - y) / (v - y)
                    for (x, y), (u, v) in zip(points, points[1:]) if y >= level > v]
            require(down, "Missing threshold crossing")
            ans[f"FSC_{level}_F{name}_A"] = round(1 / down[-1], 2)
    for name, rows in groups(d["motion"], "trajectory").items():
        series = sorted((int(r["position"]), float(r["rmsd_from_start_A"])) for r in rows)
        require([i for i, x in series] == list(range(1, 11)), "Missing motion sample")
        ans[name + "_end_A"] = series[-1][1]
        ans[name + "_peak_A"] = max(x for _, x in series)
    chains = d["chains"]
    ans["residues"] = sum(int(r["residues"]) for r in chains)
    ans["KPR_residues"] = sum(int(r["residues"]) for r in chains if r["chain"] in {"K", "P", "R"})
    ans["KPR_pct"] = round(100 * ans["KPR_residues"] / ans["residues"], 2)
    ans["chain_MSD_rho"] = corr(*(ranks([float(r[k]) for r in chains])
                                  for k in ("atom_pc1_msd_A2", "cg130_pc2_msd_A2")))
    for key, count in Counter(r["stage"] for r in d["backmap"]).items():
        ans["starting_" + key] = count
    ans["frames_false_links"] = sum(int(r["false_links"]) > 0 for r in d["backmap"])
    ans["frames_broken"] = [r["frame"] for r in d["backmap"] if int(r["breaks"])]
    return ans


def track_b(d):
    ans = {"library": len(d["stereo"])}
    for k in ("avgflow", "rdkit"):
        ans[k + "_matched"] = sum(int(r[k + "_match"]) for r in d["stereo"])
        ans[k + "_other"] = ans["library"] - ans[k + "_matched"]
    for key, rows in groups(d["pairs"], "sample").items():
        x, y = ([float(r[k]) for r in rows] for k in ("x", "y"))
        ans[key + "_n"] = len(rows)
        ans[key + "_rho"] = corr(ranks(x), ranks(y))
        if key.startswith("inputs"):
            x, y = ([min(10, v) for v in seq] for seq in (x, y))
        ans[key + "_r"] = corr(x, y)
    return ans


def frame_checks(d):
    ref = d["reference"][0]
    frames = d["frames"]
    baseline, = [r for r in frames if r["role"] == "REF"]
    dynamic = [r for r in frames if r["role"] == "DYNAMIC_PRIMARY"]
    stages = {r["frame"]: r["stage"] for r in d["backmap"]}
    require(len(stages) == len(dynamic) == 10 and
            all(stages[r["frame"]] == r["stage"] for r in dynamic), "Starting stages disagree")
    out = {}
    for r in frames:
        def n(key):
            return float(r[key])

        pr_ratio = n("PR") / float(ref["PR_bsa_A2"])
        tests = {
            "G1_RMSD": n("rmsd") > 4.5,
            "G2_PR_BSA_low": pr_ratio < 0.4, "G2_PR_BSA_high": pr_ratio > 1.5,
            "G2_KP_BSA_low": n("KP") / float(ref["KP_bsa_A2"]) < 0.6,
            "G3_n_segments": n("segments") != 6, "G3_caps_mismatch": n("caps") != 1,
            "G3_cross_gap_link": n("bonds") > 0 or n("short_gap") > 0,
            "G3_pep_CN": n("max_CN") > 1.5, "G4_Rama": n("rama") < 80,
            "G4_RotOut": n("rot") > 8, "G4_Clash": n("clash") > 5,
            "G4_Inter2p5": n("inter") > 0, "G4_CA_Chiral": n("inverted") > 0,
            "G4_NonProCis": n("cis") > 0, "G4_EM_Fmax": n("force") >= 200 or not n("converged"),
            "G5_PosRes": n("posres") > 2.5 * float(baseline["posres"]),
            "G7_StageMismatch": r["role"] == "DYNAMIC_PRIMARY" and r["stage"] != "PRE-NVT",
        }
        for pair in ("PR", "KR", "KP"):
            tests[f"G5_{pair}_RF"] = n(pair + "_RF") >= 0
        if r["role"] != "CTRL_START_STATE":
            tests["G6a_NB_in_box"] = n("in_box") > 0
            if r["hit_ligand"] != "":
                tests["G6b_NB_lig_clash"] = n("hit_ligand") > 0
        failed = sorted(k for k, v in tests.items() if v)
        out[r["frame"]] = failed or ["PASS"]

    summary = {}
    for role, subset in groups(frames, "role").items():
        summary[role + "_pass"] = sum(out[r["frame"]] == ["PASS"] for r in subset)
    for col in ("rama", "rot", "clash"):
        for suffix in ("0", ""):
            summary[col + suffix + "_median"] = round(stats.median(float(r[col + suffix]) for r in dynamic), 3)
    for pair in ("PR", "KR", "KP"):
        summary[pair + "_nonnegative_RF"] = [r["frame"] for r in dynamic if float(r[pair + "_RF"]) >= 0]
    for k in ("in_box", "hit_ligand", "backside"):
        vals = [int(float(r[k])) for r in frames if r[k] != ""]
        summary[k + "_n_min_max"] = [len(vals), min(vals), max(vals)]
    polar = [float(r["PR_polar_pct"]) for r in d["backmap"]]
    summary["PR_polar_pct_min_max"] = [min(polar), max(polar)]
    for k in ("mean_all", "mean_core"):
        value = {r["protomer"]: float(r[k]) for r in d["density"]}
        summary[k + "_P2_vs_P1_P3_pct"] = [round(100 * value["P2"] / value[i], 1) for i in ("P1", "P3")]
    return summary, out


def top(values, k):
    require(len(values) >= k, "Incomplete pool")
    return set(sorted(values, key=lambda i: (values[i], i))[:k])


def rankings(d):
    all_rows = {r["id"]: r for r in d["scores"] if r["control"] == "0"}
    reduced = {i: r for i, r in all_rows.items() if r["macro"] == r["pains"] == "0"}
    require((len(all_rows), len(reduced)) == (300, 284), "Wrong ranking pools")
    old = {r["id"] for r in d["overlay"]}
    require(len(old) == 50 and old <= all_rows.keys(), "Invalid historical top 50")
    frames = ("6CM9_ref", "frame_02", "frame_03", "frame_04")
    overlaps, paired = {}, {}

    for pool in (all_rows, reduced):
        def best(prefix, subset):
            return {i: min(float(r[prefix + "_" + f]) for f in subset) for i, r in pool.items()}

        def compare(a, b):
            return [len(top(a, 50) & top(b, 50)), corr(ranks(a.values()), ranks(b.values()))]

        for kind in ("rig", "flx", "net"):
            prefix = "rel_" + kind
            ensemble = best(prefix, frames)
            for frame in frames:
                single = best(prefix, [frame])
                overlaps[f"{len(pool)}_{kind}_{frame}"] = [
                    len(top(single, k) & top(ensemble, k)) for k in (50, 100)]
            paired[f"{len(pool)}_{kind}"] = compare(
                best("leg_" + kind, frames[1:]), best(prefix, frames[1:]))
        if pool is all_rows:
            paired["mixed_300"] = compare(best("leg_flx", frames[1:]), best("rel_net", frames))
        else:
            paired["retained"] = sorted(top(best("rel_net", frames), 50) & old)

    selected = [r for r in d["scores"] if r["selected"] == "1"]
    require(len(selected) == 50, "Wrong recorded selection")

    def winning_frame(r, kind):
        return min(frames, key=lambda f: float(r[f"rel_{kind}_{f}"]))

    paired["selected_missing_pH"] = sum(int(r["blank"]) for r in selected)
    paired["selected_frame_changes"] = sum(
        winning_frame(r, "flx") != winning_frame(r, "net") for r in selected)
    return overlaps, paired


def residuals(d):
    out = {}
    for version, rows in groups(d["components"], "version").items():
        require(len({(r["id"], r["frame"]) for r in rows}) == 1272, "Missing score pair")
        for kind in ("pure", "net"):
            delta = [abs(Decimal(r["reported"]) - Decimal(r[kind])) for r in rows]
            med = stats.median(delta)
            out[f"{version}_{kind}"] = [
                str(med), float(med.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)), float(max(delta))]
    out["rescore_missing_total"] = [sum(int(r["missing_gnina"]) for r in d["rescore"]), len(d["rescore"])]
    return out


def geometry(d):
    out = {}
    for label in ("poses", "overlay"):
        for row in d[label]:
            require(row["first_header"].split() == ["MODEL", "0"], "Invalid first block")
        out[label + "_model0"] = len(d[label])
    out["box2_nonprobe_n"] = len(d["box2"])
    clashes = [r for r in d["box2"] if float(r["reported"]) < 0 and float(r["distance_A"]) < 2]
    out["box2_negative_lt2"] = sorted([r["frame"], float(r["distance_A"])] for r in clashes)
    out["hbond_counts"] = [sum(int(r[k]) for r in d["hbonds"])
                           for k in ("loose_pairs", "strict_pairs", "loose_res", "strict_res")]
    for r in d["boundary"]:
        squared = sum(int(r[f"component{i}"]) for i in (1, 2, 3))
        out[r["chain"] + "_" + r["side"] + "_A"] = round(math.sqrt(squared) / 1000, 2)
    distances = {}
    for r in d["overlay"]:
        # Per-cap nearest squared distances use units of 10^-6 square angstroms.
        d2 = min(int(r[f"d2_{j:02}"]) for j in range(1, 24))
        distances[r["id"]] = math.sqrt(d2) / 1000
    for cutoff in (2, 3):
        out[f"overlay_lt{cutoff}"] = sorted([i, round(x, 3)] for i, x in distances.items() if x < cutoff)
    sample, = [r for r in d["overlay"] if r["id"] == "M148"]
    pair = {r["version"]: r for r in d["components"]
            if r["id"] == sample["id"] and r["frame"] == sample["frame"]}
    out["M148_deltas_and_rmsd"] = [
        float(Decimal(pair["relaxed"][k]) - Decimal(pair["legacy"][k]))
        for k in ("reported", "net")] + [float(sample["rmsd_A"])]
    return out


def calculate(d):
    summary, gates = frame_checks(d)
    overlap, matched = rankings(d)
    return {"A": track_a(d), "B": track_b(d), "interface": summary, "frames": gates,
            "overlap": overlap, "paired": matched, "residuals": residuals(d), "geometry": geometry(d)}


def report(r):
    a, b, s, g = (r[k] for k in ("A", "B", "interface", "geometry"))
    lines = [
        "# EMPIAR-10177 | numerical reproduction", "",
        "## A | Fourier shell correlation and motion", "",
        "| Position | FSC 0.143 (Å) | FSC 0.5 (Å) |", "|---|---:|---:|",
    ]
    for i in (1, 4, 7, 10):
        lines.append(f"| {i} | {a[f'FSC_0.143_F{i}_A']:.2f} | {a[f'FSC_0.5_F{i}_A']:.2f} |")
    lines += [
        "", f"KPR: {a['KPR_residues']}/{a['residues']} residues. Chain MSD rho = {a['chain_MSD_rho']}.",
        f"Starting structures: {a['starting_PRE-NVT']} PRE-NVT and {a['starting_POST-NVT']} POST-NVT.",
        "", "## B | historical score comparisons", "",
        f"Stereo constraints unmatched (AvgFlow): {b['avgflow_other']}/{b['library']}. "
        f"Indeterminate (RDKit): {b['rdkit_other']}/{b['library']}.", "",
        "| Comparison | n | Pearson r | Spearman rho |", "|---|---:|---:|---:|",
    ]
    for key in ("inputs_1", "inputs_2", "engines_1", "engines_2"):
        lines.append(f"| {key} | {b[key+'_n']} | {b[key+'_r']:.4f} | {b[key+'_rho']:.4f} |")
    lines += [
        "", "## Phase 3 | interface and local geometry", "",
        f"P2 mean density relative to P1 and P3 (%): {s['mean_all_P2_vs_P1_P3_pct']}.",
        f"Median clashscore across ten dynamic frames: {s['clash0_median']} to {s['clash_median']}.",
        f"Local gate: reference {s['REF_pass']}/1, dynamic {s['DYNAMIC_PRIMARY_pass']}/10, "
        f"control {s['CTRL_START_STATE_pass']}/1.", "",
        "| Structure | Pass or failed criteria |", "|---|---|",
    ]
    for frame, reasons in r["frames"].items():
        lines.append(f"| {frame} | {', '.join(reasons)} |")
    lines += [
        "", "## Historical overlaps only", "",
        "These comparisons cannot establish enrichment or binding activity.", "",
        "| Pool, score, single frame vs four frames | Top 50 | Top 100 |", "|---|---:|---:|",
    ]
    for label, (k, j) in r["overlap"].items():
        lines.append(f"| {label} | {k} | {j} |")
    lines += [
        "", f"Legacy retention: {len(r['paired']['retained'])}/50.",
        f"Relaxed pure residual (exact median, rounded median, max): {r['residuals']['relaxed_pure']}.",
        f"Relaxed reported vs post-hoc score, maximum gap: {r['residuals']['relaxed_net'][2]}.",
        f"Chain S endpoint distances (Å): {g['S_left_A']}, {g['S_right_A']}.",
        f"Counterfactual cap overlay: {len(g['overlay_lt3'])}/50 below 3 Å, "
        f"{len(g['overlay_lt2'])}/50 below 2 Å.",
        f"Box 2 negative scores with distance below 2 Å: {len(g['box2_negative_lt2'])}/{g['box2_nonprobe_n']}.",
    ]
    return "\n".join(lines) + "\n"


def verify(results):
    baseline = json.loads((ROOT / "expected.json").read_text(encoding="utf-8"))
    require(set(baseline) == set(results), "Reference section mismatch")
    for section, keys in baseline.items():
        for key, expected in keys.items():
            if results[section].get(key) != expected:
                raise ValueError(f"Reference mismatch: {section}/{key}")
    # Hash canonical LF content so that Windows text checkouts give the same result.
    digest = json.loads((ROOT / "inputs.json").read_text(encoding="utf-8"))
    require(set(digest) == set(SIZES), "Input manifest mismatch")
    for name, expected in digest.items():
        text = (ROOT / "data" / (name + ".csv")).read_text(encoding="utf-8")
        require(hashlib.sha256(text.encode()).hexdigest() == expected, f"Input changed: {name}")
    return sum(map(len, baseline.values()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="Create a new directory for results.json and report.md")
    args = parser.parse_args()
    results = calculate(load())
    count = verify(results)
    rendered = report(results)
    if args.out:
        args.out.mkdir(exist_ok=False)
        with (args.out / "results.json").open("x", encoding="utf-8") as f:
            json.dump(results, f, indent=2, allow_nan=False)
        with (args.out / "report.md").open("x", encoding="utf-8") as f:
            f.write(rendered)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(errors="backslashreplace")
    print(rendered)
    print(f"PASS | {len(SIZES)} input tables | {count} reference checks")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, ArithmeticError, KeyError, TypeError) as exc:
        sys.exit(f"FAIL | {exc}")
