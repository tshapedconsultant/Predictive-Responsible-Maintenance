"""Model story, in plain words. This text was written before the fitting code.

Each machine run either fails or it survives. That is one Bernoulli trial:
failure has probability p, and survival has probability 1 - p.

p is not one shared number. It is the logistic function σ of a weighted sum.
The weights are the parameters. σ(z) = 1 / (1 + e^{-z}), so p is always
between 0 and 1. The sum z is in natural-log odds. The score we report later
is a different logarithm: log base 10 of the likelihood. A higher score is
better.

The sum uses three physical stresses, each in training standard-deviation
units, plus the product type:

- Temperature gap: process temperature minus air temperature.
- Mechanical power: torque times rotational speed, times 2π/60, in watts.
- Wear times torque: tool wear in minutes, times torque.

Type H is the reference machine, so it has no indicator of its own.
Type L and Type M each have a parameter: how far that type's log-odds sit
from Type H at the same three stresses.

We do not use UDI, Product ID, or the failure-mode flags TWF, HDF, PWF, OSF,
and RNF. Those flags leak the answer.

Runs are grouped by UDI. The groups are shuffled with seed 42 and cut into
60% train, 20% validation, and 20% locked test. Parameters are found on
train only. The training mean and standard deviation of each stress are fixed
before validation is scored. The locked test file is written once. A later
run refuses to rewrite that file and refuses to reset opened or scored.
This script does not score the locked test.

Model A finds its parameters by climbing the ordinary score, where every
training run counts once. That is maximum likelihood.

Model B finds its parameters by climbing a weighted score. A failure is
counted more than a survival. The training weight for a class is
n / (2 * how many training runs are in that class). This is the usual
"balanced" upweighting. On this training set that is about 15.08 for a
failure and about 0.52 for a survival, so a failure has about 29 times
the weight of a survival. The weight is used only to find the parameters.
When the two models are compared, every run counts once again, in the
ordinary log10 likelihood.

Calibration uses bins of predicted probability, 0.1 wide, from 0 to 1.
In a bin, the gap is the average predicted probability minus the fraction of
runs that failed. Positive means overconfident. Negative means underconfident.
The average gap is the mean of the absolute gaps, weighted by how many runs
sit in the bin. Empty bins are skipped. That is the one calibration number.

The runs inside one probability bin do not share a single failure chance.
Their failure count is a Poisson binomial: a sum of Bernoulli trials with
different probabilities. The Wilson interval below treats that count as if
it were binomial, with one shared chance equal to the observed fraction.
That is a description of the observed fraction under a shared-chance
approximation. It is not an exact test of every run's probability.
The interval uses z = 1.96 and stays between 0 and 1, including when the
failure rate is near 3% and a bin has few runs. A symmetric Normal band,
predicted probability plus or minus 1.96 standard errors, can fall below 0
in those bins, so it is not used. If the average predicted probability sits
above the Wilson interval, the bin is overconfident. If it sits below, the
bin is underconfident. Inside the interval, the bin is called calibrated.
The band is a description of the bin, not a second calibration number.
The average gap does not use it.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "raw_data" / "ai4i2020.csv"
DATA = ROOT / "data"
SEED = 42
BIN_EDGES = [i / 10 for i in range(11)]

STRESS_NAMES = ("temp_diff", "power", "wear_torque")
PARAM_NAMES = (
    "intercept",
    "temp_diff",
    "power",
    "wear_torque",
    "type_L",
    "type_M",
)

AIR = "Air temperature [K]"
PROCESS = "Process temperature [K]"
SPEED = "Rotational speed [rpm]"
TORQUE = "Torque [Nm]"
WEAR = "Tool wear [min]"
TYPE = "Type"
FAIL = "Machine failure"
UDI = "UDI"


def softplus(z: float) -> float:
    if z > 30:
        return z
    if z < -30:
        return math.exp(z)
    return math.log1p(math.exp(z))


def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


def bernoulli_log(y: int, z: float) -> float:
    """Natural log of a Bernoulli probability. Stable for large z."""
    sp = softplus(z)
    if y == 1:
        return z - sp
    return -sp


def dot(row: list[float], beta: list[float]) -> float:
    return sum(x * b for x, b in zip(row, beta))


def solve_linear(hessian: list[list[float]], gradient: list[float]) -> list[float]:
    """Solve H step = gradient. H is symmetric and should be positive definite."""
    n = len(gradient)
    a = [hessian[i][:] + [gradient[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(a[r][col]))
        if abs(a[pivot][col]) < 1e-12:
            raise RuntimeError("The Hessian is singular. The fit did not find unique parameters.")
        a[col], a[pivot] = a[pivot], a[col]
        scale = a[col][col]
        for j in range(col, n + 1):
            a[col][j] /= scale
        for r in range(n):
            if r == col:
                continue
            factor = a[r][col]
            if factor == 0:
                continue
            for j in range(col, n + 1):
                a[r][j] -= factor * a[col][j]
    return [a[i][n] for i in range(n)]


def weighted_loglik(x_rows: list[list[float]], y: list[int], weights: list[float], beta: list[float]) -> float:
    total = 0.0
    for row, yi, w in zip(x_rows, y, weights):
        total += w * bernoulli_log(yi, dot(row, beta))
    return total


def fit_logistic(x_rows: list[list[float]], y: list[int], weights: list[float]) -> tuple[list[float], int]:
    """Climb the weighted natural-log likelihood. Returns parameters and iterations."""
    p = len(x_rows[0])
    beta = [0.0] * p
    iterations = 0
    for _ in range(60):
        iterations += 1
        grad = [0.0] * p
        hess = [[0.0] * p for _ in range(p)]
        for row, yi, w in zip(x_rows, y, weights):
            pi = sigmoid(dot(row, beta))
            resid = w * (yi - pi)
            curvature = w * pi * (1.0 - pi)
            for j in range(p):
                grad[j] += row[j] * resid
                for k in range(j, p):
                    hess[j][k] += row[j] * row[k] * curvature
        for j in range(p):
            for k in range(j):
                hess[j][k] = hess[k][j]
        step = solve_linear(hess, grad)
        if max(abs(s) for s in step) < 1e-10:
            return beta, iterations
        base = weighted_loglik(x_rows, y, weights, beta)
        accepted = False
        for _shrink in range(30):
            trial = [b + s for b, s in zip(beta, step)]
            if weighted_loglik(x_rows, y, weights, trial) >= base - 1e-10:
                beta = trial
                accepted = True
                break
            step = [s * 0.5 for s in step]
        if not accepted:
            raise RuntimeError("The climb could not find a step that raised the weighted score.")
    raise RuntimeError("The climb did not settle within 60 iterations.")


def log10_score(x_rows: list[list[float]], y: list[int], beta: list[float]) -> float:
    """Ordinary log10 likelihood. Every run counts once. Higher is better."""
    total = 0.0
    for row, yi in zip(x_rows, y):
        total += bernoulli_log(yi, dot(row, beta)) / math.log(10)
    return total


def predict(x_rows: list[list[float]], beta: list[float]) -> list[float]:
    return [sigmoid(dot(row, beta)) for row in x_rows]


def wilson_bounds(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson interval for k failures in n runs. Stays inside 0 and 1."""
    if n <= 0:
        return 0.0, 1.0
    phat = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (phat + z2 / (2.0 * n)) / denom
    margin = z * math.sqrt(phat * (1.0 - phat) / n + z2 / (4.0 * n * n)) / denom
    return max(0.0, center - margin), min(1.0, center + margin)


def calibration(probabilities: list[float], y: list[int]) -> dict:
    bins = []
    n_all = len(y)
    abs_sum = 0.0
    signed_sum = 0.0
    for b in range(10):
        lo = BIN_EDGES[b]
        hi = BIN_EDGES[b + 1]
        idx = []
        for i, p in enumerate(probabilities):
            if b < 9 and lo <= p < hi:
                idx.append(i)
            elif b == 9 and lo <= p <= hi:
                idx.append(i)
        n = len(idx)
        if n == 0:
            continue
        k = sum(y[i] for i in idx)
        p_bar = sum(probabilities[i] for i in idx) / n
        rate = k / n
        signed = p_bar - rate
        band_lo, band_hi = wilson_bounds(k, n)
        if p_bar > band_hi:
            word = "overconfident"
        elif p_bar < band_lo:
            word = "underconfident"
        else:
            word = "calibrated"
        # Published results.json marks a bin rough when a Normal approximation
        # would be thin: fewer than 5 expected failures or survivals at the
        # bin's average predicted probability. The reading above uses Wilson.
        # The page does not display this flag.
        rough = (n * p_bar < 5.0) or (n * (1.0 - p_bar) < 5.0)
        bins.append(
            {
                "bin": f"{lo:.1f} to {hi:.1f}",
                "n": n,
                "failures": k,
                "predicted": p_bar,
                "failed_fraction": rate,
                "gap": signed,
                "band_low": band_lo,
                "band_high": band_hi,
                "reading": word,
                "normal_approximation_rough": rough,
            }
        )
        abs_sum += n * abs(signed)
        signed_sum += n * signed
    if n_all == 0:
        raise RuntimeError("No runs to calibrate.")
    return {
        "average_gap": abs_sum / n_all,
        "signed_gap_not_the_calibration_number": signed_sum / n_all,
        "mean_predicted": sum(probabilities) / n_all,
        "failure_fraction": sum(y) / n_all,
        "bins": bins,
    }


def direction_word(table: dict) -> str:
    signed = table["signed_gap_not_the_calibration_number"]
    if signed > 0:
        return "overconfident"
    if signed < 0:
        return "underconfident"
    return "calibrated"


def load_raw() -> tuple[list[str], list[dict[str, str]]]:
    if not RAW.exists():
        raise SystemExit(f"Missing {RAW}. The real AI4I file is not in the project.")
    with RAW.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise SystemExit("The CSV has no header.")
        rows = list(reader)
        return list(reader.fieldnames), rows


def split_groups(rows: list[dict[str, str]]) -> tuple[list[str], list[str], list[str], int]:
    grouped: dict[str, int] = defaultdict(int)
    for row in rows:
        grouped[row[UDI]] += 1
    repeated = sum(1 for count in grouped.values() if count > 1)
    ids = sorted(grouped, key=lambda u: int(u))
    random.Random(SEED).shuffle(ids)
    n = len(ids)
    n_train = int(round(n * 0.60))
    n_val = int(round(n * 0.20))
    train_ids = ids[:n_train]
    val_ids = ids[n_train : n_train + n_val]
    test_ids = ids[n_train + n_val :]
    if len(train_ids) + len(val_ids) + len(test_ids) != n:
        raise RuntimeError("The 60/20/20 cut did not use every UDI group.")
    return train_ids, val_ids, test_ids, repeated


def seal_locked_test(
    fieldnames: list[str],
    rows: list[dict[str, str]],
    test_ids: list[str],
    directory: Path | None = None,
) -> dict:
    """Write the locked test once.

    If the csv or the seal already exists, this raises and writes nothing.
    It does not reset opened or scored.
    """
    data_dir = directory or DATA
    sealed_path = data_dir / "locked_test.csv"
    seal_path = data_dir / "locked_test_seal.json"
    if sealed_path.exists() or seal_path.exists():
        if not sealed_path.exists() or not seal_path.exists():
            raise SystemExit(
                "The locked test is incomplete. Refusing to create a new file or a new seal."
            )
        seal = json.loads(seal_path.read_text(encoding="utf-8"))
        digest = hashlib.sha256(sealed_path.read_bytes()).hexdigest()
        if digest != seal.get("sha256"):
            raise SystemExit(
                "locked_test.csv does not match its seal. "
                "Refusing to replace the file or reset opened and scored."
            )
        raise SystemExit(
            "A locked test is already sealed "
            f"(opened={bool(seal.get('opened'))}, scored={bool(seal.get('scored'))}). "
            "This script will not rewrite locked_test.csv or reset those flags."
        )

    test_id_set = set(test_ids)
    test_rows = [row for row in rows if row[UDI] in test_id_set]
    data_dir.mkdir(exist_ok=True)
    with sealed_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(test_rows)
    digest = hashlib.sha256(sealed_path.read_bytes()).hexdigest()
    seal = {
        "file": "data/locked_test.csv",
        "udi_groups": len(test_ids),
        "rows": len(test_rows),
        "sha256": digest,
        "seed": SEED,
        "opened": False,
        "scored": False,
        "note": "Sealed. This script does not read the file back and does not score it.",
    }
    seal_path.write_text(json.dumps(seal, indent=2), encoding="utf-8")
    return seal


def write_split_ids(train_ids: list[str], val_ids: list[str], test_ids: list[str]) -> None:
    path = DATA / "split_udis.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(["UDI", "split"])
        for udi in train_ids:
            writer.writerow([udi, "train"])
        for udi in val_ids:
            writer.writerow([udi, "validation"])
        for udi in test_ids:
            writer.writerow([udi, "locked_test"])


def parse_run(row: dict[str, str]) -> tuple[float, float, float, str, int]:
    air = float(row[AIR])
    process = float(row[PROCESS])
    rpm = float(row[SPEED])
    torque = float(row[TORQUE])
    wear = float(row[WEAR])
    product_type = row[TYPE].strip()
    failed = int(row[FAIL])
    if product_type not in {"L", "M", "H"}:
        raise SystemExit(f"Unexpected Type {product_type!r}.")
    if failed not in {0, 1}:
        raise SystemExit(f"Unexpected Machine failure {failed!r}.")
    temp_diff = process - air
    power = torque * rpm * (2.0 * math.pi / 60.0)
    wear_torque = wear * torque
    return temp_diff, power, wear_torque, product_type, failed


def design(runs: list[tuple[float, float, float, str, int]], center: list[float], scale: list[float]) -> tuple[list[list[float]], list[int]]:
    x_rows = []
    y = []
    for temp_diff, power, wear_torque, product_type, failed in runs:
        raw = (temp_diff, power, wear_torque)
        z = [(value - mu) / sd for value, mu, sd in zip(raw, center, scale)]
        x_rows.append([1.0, z[0], z[1], z[2], 1.0 if product_type == "L" else 0.0, 1.0 if product_type == "M" else 0.0])
        y.append(failed)
    return x_rows, y


def train_center_scale(runs: list[tuple[float, float, float, str, int]]) -> tuple[list[float], list[float]]:
    columns = [[run[j] for run in runs] for j in range(3)]
    center = []
    scale = []
    n = len(runs)
    for values in columns:
        mu = sum(values) / n
        var = sum((value - mu) ** 2 for value in values) / n
        sd = math.sqrt(var)
        if sd == 0:
            raise SystemExit("A stress has no spread on the training runs, so it cannot be standardized.")
        center.append(mu)
        scale.append(sd)
    return center, scale


def class_weights(y: list[int]) -> list[float]:
    n = len(y)
    n_fail = sum(y)
    n_ok = n - n_fail
    if n_fail == 0 or n_ok == 0:
        raise SystemExit("Training has only one class, so balanced weights are undefined.")
    w_fail = n / (2.0 * n_fail)
    w_ok = n / (2.0 * n_ok)
    return [w_fail if yi == 1 else w_ok for yi in y]


def evaluate(name: str, x_rows: list[list[float]], y: list[int], beta: list[float]) -> dict:
    if name == "locked_test":
        raise SystemExit("locked_test is sealed. The student has not asked to open it.")
    probabilities = predict(x_rows, beta)
    table = calibration(probabilities, y)
    return {
        "split": name,
        "runs": len(y),
        "failures": sum(y),
        "score_log10": log10_score(x_rows, y, beta),
        "average_gap": table["average_gap"],
        "direction": direction_word(table),
        "mean_predicted": table["mean_predicted"],
        "failure_fraction": table["failure_fraction"],
        "bins": table["bins"],
    }


def simulated_self_check() -> str:
    """A labeled simulation, separate from the machine data, to check the fitter."""
    rng = random.Random(123)
    n = 4000
    truth = [-1.5, 0.7, -0.4, 0.9, 0.5, 0.1]
    x_rows = []
    y = []
    for _ in range(n):
        row = [1.0, rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1), 1.0 if rng.random() < 0.5 else 0.0, 1.0 if rng.random() < 0.3 else 0.0]
        p = sigmoid(dot(row, truth))
        x_rows.append(row)
        y.append(1 if rng.random() < p else 0)
    beta, _ = fit_logistic(x_rows, y, [1.0] * n)
    err = max(abs(b - t) for b, t in zip(beta, truth))
    # Intercept-only: three failures in twelve trials. logit(0.25) = log(1/3).
    y_small = [1, 0, 0, 0] * 3
    x_small = [[1.0] for _ in y_small]
    beta_small, _ = fit_logistic(x_small, y_small, [1.0] * len(y_small))
    intercept_err = abs(beta_small[0] - math.log(0.25 / 0.75))
    if err > 0.25 or intercept_err > 1e-6:
        raise RuntimeError(f"Simulated self-check failed. max error {err:.3f}, intercept error {intercept_err:.3e}.")
    return f"Simulated self-check passed (not machine data). Largest parameter error {err:.3f}."


def constant_score(y: list[int]) -> float:
    n = len(y)
    k = sum(y)
    p = k / n
    return k * math.log10(p) + (n - k) * math.log10(1 - p)


def main() -> None:
    if len(sys.argv) > 1:
        raise SystemExit("This script fits train and scores validation only. It will not open locked_test.")
    check_line = simulated_self_check()
    fieldnames, rows = load_raw()
    train_ids, val_ids, test_ids, repeated = split_groups(rows)
    seal = seal_locked_test(fieldnames, rows, test_ids)
    write_split_ids(train_ids, val_ids, test_ids)

    train_set = set(train_ids)
    val_set = set(val_ids)
    train_raw = [parse_run(row) for row in rows if row[UDI] in train_set]
    val_raw = [parse_run(row) for row in rows if row[UDI] in val_set]
    # Drop the full table, including the locked rows, before fitting.
    del rows

    center, scale = train_center_scale(train_raw)
    x_train, y_train = design(train_raw, center, scale)
    x_val, y_val = design(val_raw, center, scale)
    ones = [1.0] * len(y_train)
    balanced = class_weights(y_train)

    beta_a, iter_a = fit_logistic(x_train, y_train, ones)
    beta_b, iter_b = fit_logistic(x_train, y_train, balanced)
    score_a_train = log10_score(x_train, y_train, beta_a)
    score_b_train = log10_score(x_train, y_train, beta_b)
    if score_b_train > score_a_train + 1e-6:
        raise RuntimeError("Model B beat Model A on the training score it does not maximize. The fitter is wrong.")

    models = {
        "A_unweighted": {
            "parameters": dict(zip(PARAM_NAMES, beta_a)),
            "iterations": iter_a,
            "train": evaluate("train", x_train, y_train, beta_a),
            "validation": evaluate("validation", x_val, y_val, beta_a),
        },
        "B_class_weighted": {
            "parameters": dict(zip(PARAM_NAMES, beta_b)),
            "iterations": iter_b,
            "weight_failure": balanced[y_train.index(1)],
            "weight_survival": balanced[y_train.index(0)],
            "train": evaluate("train", x_train, y_train, beta_b),
            "validation": evaluate("validation", x_val, y_val, beta_b),
        },
    }

    report = {
        "check": check_line,
        "repeated_udi_groups": repeated,
        "standardization_train": {
            name: {"mean": mu, "sd": sd} for name, mu, sd in zip(STRESS_NAMES, center, scale)
        },
        "constant_train_score_fitter_check": constant_score(y_train),
        "models": models,
        "locked_test_seal": seal,
        "type_H_is_reference": True,
        "average_gap_definition": (
            "Bins of width 0.1. Gap in a bin = average predicted probability minus failure fraction. "
            "Average gap = run-weighted mean of the absolute bin gaps."
        ),
    }
    (DATA / "train_validation_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print_report(report)


def print_report(report: dict) -> None:
    print(report["check"])
    print(f"UDI groups that contain more than one run: {report['repeated_udi_groups']}")
    seal = report["locked_test_seal"]
    print(f"LOCKED TEST sealed: {seal['rows']} rows, sha256 {seal['sha256'][:12]}…, not scored.")
    print()
    std = report["standardization_train"]
    print("Training standardization (mean, sd):")
    for name in STRESS_NAMES:
        print(f"  {name}: mean {std[name]['mean']:.4f}, sd {std[name]['sd']:.4f}")
    print()
    for key, title in (("A_unweighted", "Model A, unweighted maximum likelihood"), ("B_class_weighted", "Model B, class-weighted")):
        model = report["models"][key]
        print(title)
        params = model["parameters"]
        for name in PARAM_NAMES:
            print(f"  parameter {name}: {params[name]: .4f}")
        if key == "B_class_weighted":
            print(f"  training weight on a failure: {model['weight_failure']:.2f}")
            print(f"  training weight on a survival: {model['weight_survival']:.2f}")
        print(f"  Type L versus Type H log-odds: {params['type_L']: .4f} (odds factor {math.exp(params['type_L']):.3f})")
        for split in ("train", "validation"):
            block = model[split]
            print(
                f"  {split}: score {block['score_log10']:.2f}, "
                f"average gap {block['average_gap']:.4f}, {block['direction']}, "
                f"mean predicted {block['mean_predicted']:.4f}, "
                f"failure fraction {block['failure_fraction']:.4f}, "
                f"failures {block['failures']} of {block['runs']}"
            )
        print("  validation bins:")
        for b in model["validation"]["bins"]:
            print(
                f"    {b['bin']}: n={b['n']}, failures={b['failures']}, "
                f"predicted={b['predicted']:.3f}, failed={b['failed_fraction']:.3f}, "
                f"gap={b['gap']:+.3f}, {b['reading']}"
            )
        print()


if __name__ == "__main__":
    main()
