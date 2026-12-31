"""Cross-check archived experiments and regenerate the report figure."""
import argparse
import csv
from itertools import product
from pathlib import Path
from statistics import mean, stdev
import sys

import scaling
from summarize_mnist import read

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "verification"
sys.path.insert(0, str(REF))
from check_forgetting import read as pilot


def verify_subset():
    seeds = range(1, 6)
    rates = {"base": .003, "fast": .03}
    controls = {}
    for variant, lr in rates.items():
        for source in ("mnist", "encoder"):
            _, groups = read(REF/f"{source}_{variant}.csv", expected_lr=lr, expected_seeds=seeds)
            for (budget, method, seed), history in groups.items():
                key = lr, budget, seed
                if source == "mnist":
                    controls[key] = history[1]
                elif history[1] != controls[key]:
                    raise ValueError(f"encoder start mismatch {key}")
                elif method == "random":
                    controls[key + ("random",)] = history

    for filename in ("hybrid", "retention_base", "retention_fast"):
        hybrid = filename == "hybrid"
        policies = [("hybrid", "")] if hybrid else list(product(
            ("prefix", "reservoir", "balanced"), ("random", "balanced")))
        allowed = rates.values() if hybrid else [rates[filename.split("_")[1]]]
        expected = set(product(allowed, (20, 80), seeds, policies, range(1, 6)))
        with (REF/f"{filename}.csv").open(newline="") as f:
            for row in csv.DictReader(f):
                key = float(row["lr"]), int(row["budget"]), int(row["seed"])
                stage = int(row["stage"])
                policy = (row["method"], "") if hybrid else (row["keep"], row["draw"])
                trial = (*key, policy, stage)
                if trial not in expected:
                    raise ValueError(f"duplicate or unexpected trial {trial}")
                expected.remove(trial)
                scores = [float(row[f"task{i}"]) for i in range(1, stage+1)]
                if any(not 0 <= v <= 100 for v in scores) or mean(scores) != float(row["average"]):
                    raise ValueError(f"bad score {trial}")
                if stage == 1 and scores != controls[key]:
                    raise ValueError(f"mismatched start {trial}")
                if policy == ("prefix", "random") and scores != controls[key+("random",)][stage]:
                    raise ValueError(f"unmatched retention control {trial}")
        if expected:
            raise ValueError(f"missing rows in {filename}")


def figure(results):
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 920 375">',
           '<title>Final accuracy rises as the share of replay increases</title>',
           '<rect width="920" height="375" rx="14" fill="#101c30"/>',
           '<g fill="#f1f5fb" font-family="sans-serif" font-size="14">']
    colors = ("#ffb86b", "#6ddad1", "#bcacff")
    for i, (budget, color) in enumerate(zip(scaling.BUDGETS, colors)):
        out.append(f'<text x="{285+i*135}" y="31" fill="{color}">{budget} slots</text>')
    for panel, dataset in enumerate(scaling.DATASETS):
        x = 55 + 450*panel
        title = ("MNIST", "Fashion-MNIST")[panel]
        out.append(f'<text x="{x}" y="69" font-size="19" font-weight="bold">{title}</text>')
        for pct in range(0, 101, 20):
            y = 300-2.1*pct
            out.append(f'<path d="M{x} {y}h360" stroke="#33445a"/>')
            out.append(f'<text x="{x-7}" y="{y+5}" text-anchor="end">{pct}%</text>')
        for j, count in enumerate(scaling.COUNTS):
            out.append(f'<text x="{x+120*j}" y="325" text-anchor="middle">{128//count}:1</text>')
        for budget, color in zip(scaling.BUDGETS, colors):
            points = []
            for j, count in enumerate(scaling.COUNTS):
                values = [results[dataset, budget, count, s]["final"] for s in range(1, 7)]
                px, py = x+120*j, 300-2.1*mean(values)
                points.append(f"{px},{py:.2f}")
                out.append(f'<circle cx="{px}" cy="{py:.2f}" r="4" fill="{color}"/>')
                if j == 3:
                    offset = [17, 6, -8][scaling.BUDGETS.index(budget)] if panel else [10, 5, 0][scaling.BUDGETS.index(budget)]
                    out.append(f'<text x="{px+8}" y="{py+offset:.2f}" fill="{color}">{mean(values):.1f}</text>')
            out.append(f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" stroke-width="2"/>')
    out.append('<text x="460" y="358" text-anchor="middle">Incoming-to-replay ratio per full batch</text></g></svg>')
    return "\n".join(out)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-figure", action="store_true")
    args = parser.parse_args()
    pilot(REF/"forgetting.csv")
    verify_subset()
    results = scaling.read(REF/"scaling.csv")
    path = ROOT/"docs"/"replay-ratio.svg"
    svg = figure(results)
    if args.write_figure:
        path.write_text(svg, encoding="utf-8")
    if path.read_text(encoding="utf-8") != svg:
        raise ValueError("stale report figure")
    print("10 experiment files validated, figure matched")
    for dataset in scaling.DATASETS:
        for budget in scaling.BUDGETS:
            diffs = [results[dataset, budget, 128, s]["final"] -
                     results[dataset, budget, 16, s]["final"] for s in range(1, 7)]
            print(dataset, budget, f"{mean(diffs):+.2f} ± {stdev(diffs):.2f} pp",
                  sum(d > 0 for d in diffs), "wins")


if __name__ == "__main__":
    main()
