"""Unattended, resumable student-v2 distillation pipeline for a Kaggle GPU box.

Round 0 is behaviour cloning; rounds 1..N are DAgger (generate -> train ->
evaluate).  Artefacts on disk decide what runs, so a session that hits the
12 h cap resumes with the same command.  After the last round (or when the
time limit nears, reserving ``GUARD_HOURS``) a ``model_final`` is trained from
the last model on all shards and evaluated; the best of the final model and
the round models is evaluated once more and written to ``final/`` +
``final.zip``.

torch and the student library are imported inside ``main`` so the process
pools in ``datagen``/``evaluate`` can use ``spawn`` from this entry point.
"""

from __future__ import annotations

import os

# CPU-only pipeline stages are much faster with single-threaded BLAS; workers
# pin it again for themselves before importing numpy/torch.  (A CUDA training
# step still uses torch's own intra-op thread pool.)
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_var] = "1"

import argparse
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_BETAS = "0.3,0.0"
# The seven v1 evaluation opponents, kept fixed so results stay comparable.
EVAL_OPPONENTS = (
    "alakazam",
    "dragapult",
    "mega_kangaskhan",
    "lucario",
    "festival_lead",
    "garchomp",
    "grimmsnarl",
)
QUICK_BETAS = (0.5, 0.0)
QUICK_OPPONENTS = 2
GUARD_HOURS = 2.0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the argument parser; defaults are the full Kaggle-run sizes."""
    parser = argparse.ArgumentParser(
        description="Behaviour cloning + DAgger student-v2 distillation with resume.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--kit", required=True, help="kit directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--betas", default=DEFAULT_BETAS,
                        help="betas per DAgger round, comma separated")
    for name, kind, default, text in (
            ("--round0-games", int, 6000, "round-0 games"),
            ("--dagger-rounds", int, 6, "DAgger rounds"),
            ("--dagger-games", int, 2400, "games per DAgger round"),
            ("--epochs0", int, 8, "round-0 epochs"),
            ("--epochs", int, 4, "DAgger-round epochs"),
            ("--final-epochs", int, 8, "final-model epochs"),
            ("--batch", int, 1024, "batch size"),
            ("--lr", float, 6e-4, "learning rate"),
            ("--d", int, 192, "model width"),
            ("--layers", int, 3, "transformer layers"),
            ("--eval-matches", int, 20, "matches per opponent per round"),
            ("--final-eval-matches", int, 50, "matches per opponent, final eval"),
            ("--workers", int, os.cpu_count() or 1, "pool workers"),
            ("--time-limit-hours", float, 11.0, "wall-clock budget"),
            ("--seed", int, 0, "base seed")):
        parser.add_argument(name, type=kind, default=default, help=text)
    parser.add_argument("--opp-weights", default="",
                        help="datagen opponent weights, e.g. 'hydrapple=14' "
                             "(unlisted opponents weigh 1; eval is unaffected)")
    parser.add_argument("--quick", action="store_true", help="tiny smoke-run sizes")
    parser.add_argument("--train-from-round", type=int, default=0,
                        help="train (rounds and final) only on shards of this round and later; "
                             "caps RAM when many rounds exist")
    parser.add_argument("--resume-from", default=None,
                        help="previous run dir (e.g. an attached notebook output); its "
                             "shards, models and reports are copied into --out first")
    return parser.parse_args(argv)


def _parse_betas(raw) -> list[float]:
    values = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    values = [str(value).strip() for value in values if str(value).strip()]
    if not values:
        raise SystemExit("--betas must contain at least one float")
    return [float(value) for value in values]


def _parse_weights(raw: str) -> dict[str, int]:
    weights = {}
    for item in str(raw or "").split(","):
        if item.strip():
            name, _, value = item.partition("=")
            weights[name.strip()] = int(value)
    return weights


def apply_quick(args: argparse.Namespace) -> None:
    """Shrink every size knob so a smoke run finishes in minutes."""
    args.round0_games, args.dagger_rounds, args.dagger_games = 16, 2, 8
    args.betas, args.epochs0, args.epochs, args.final_epochs = (
        list(QUICK_BETAS), 1, 1, 1)
    args.batch, args.eval_matches, args.final_eval_matches = 256, 2, 2


def setup_paths(kit: Path) -> None:
    """Put the kit's student package, tools and vendor dirs first on sys.path."""
    student = kit / "student"
    if not student.is_dir():
        raise FileNotFoundError(f"kit is missing the student package: {student}")
    for path in (kit / "vendor", kit / "tools", student):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def discover_kit(kit: Path) -> tuple[dict[str, Path], dict[str, Path],
                                     Path, Path]:
    """Return ``(opponents, eval_opponents, student_deck, teacher_dir)``."""
    decks = kit / "decks"
    if not decks.is_dir():
        raise FileNotFoundError(f"kit is missing the decks directory: {decks}")
    student_deck = decks / "student_dragapult.csv"
    if not student_deck.is_file():
        raise FileNotFoundError(f"missing student deck: {student_deck}")
    opponents = {p.stem[4:]: p for p in sorted(decks.glob("opp_*.csv"))}
    if not opponents:
        raise FileNotFoundError(f"no opponent decks (opp_*.csv) in {decks}")
    eval_opponents = {name: opponents[name] for name in EVAL_OPPONENTS
                      if name in opponents}
    missing = [name for name in EVAL_OPPONENTS if name not in opponents]
    if missing:
        print(f"warning: evaluation opponents missing from the kit: "
              f"{', '.join(missing)}", flush=True)
    if not eval_opponents:
        raise FileNotFoundError(
            f"none of the fixed evaluation opponents is in {decks}")
    teacher = kit / "teacher"
    if not teacher.is_dir():
        raise FileNotFoundError(f"kit is missing the teacher bundle: {teacher}")
    return opponents, eval_opponents, student_deck, teacher


def _iso(ts: float) -> str:
    return datetime.fromtimestamp(ts).isoformat(timespec="seconds")

def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0

def _read_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

def _hours_since(started: float) -> float:
    return (time.perf_counter() - started) / 3600.0

def _time_left(started: float, args: argparse.Namespace) -> bool:
    return _hours_since(started) <= args.time_limit_hours - GUARD_HOURS

def _log(started: float, text: str) -> None:
    """Print one pipeline line prefixed with the elapsed hours."""
    print(f"[{_hours_since(started):5.2f} h] {text}", flush=True)

def _pct(value) -> str:
    return "n/a" if value is None else f"{100.0 * float(value):.1f}%"

def _num(value, digits: int = 4) -> str:
    return "n/a" if value is None else f"{float(value):.{digits}f}"

def _text(value) -> str:
    return "n/a" if value is None else str(value)

def _ci(wilson) -> str:
    if not wilson or len(wilson) != 2:
        return "n/a"
    return f"[{100.0 * wilson[0]:.1f}%, {100.0 * wilson[1]:.1f}%]"


def log_exception(where: str) -> None:
    """Print a recoverable stage failure with its traceback and continue."""
    import traceback
    print(f"!! {where} failed (a later run will retry it)", flush=True)
    traceback.print_exc()


def _stage(label: str, func, *args, **kwargs):
    """Call one library stage; log the traceback and return None on failure."""
    try:
        return func(*args, **kwargs)
    except Exception:  # noqa: BLE001 - recoverable, retried on a later run
        log_exception(label)
        return None


def _record(out: Path, key: str, started: float, label: str, title: str,
            body: str) -> None:
    """Persist the stage timing and append one progress block."""
    hours = _hours_since(started)
    try:
        timings = _read_json(out / "timings.json")
        timings = timings if isinstance(timings, dict) else {}
        timings[str(key)] = round(hours, 3)
        _write_json(out / "timings.json", timings)
    except OSError:
        pass
    _append_progress(out, f"\n## {label} — {title}\n{body}\n- elapsed: {hours:.2f} h\n")


RESUME_GLOBS = ("shard_r*.npz", "stage_r*.json", "eval_r*.json", "model_r*",
                "model_final", "eval_model_final.json", "eval_final.json",
                "final", "final.zip", "timings.json", "progress.md")


def import_previous_run(src: Path, out: Path) -> list[str]:
    """Copy a previous run's artefacts into ``out``; existing files are kept."""
    if not src.is_dir():
        raise FileNotFoundError(f"--resume-from is not a directory: {src}")
    copied = []
    for pattern in RESUME_GLOBS:
        for item in sorted(src.glob(pattern)):
            target = out / item.name
            if target.exists():
                continue
            if item.is_dir():
                shutil.copytree(item, target)
            else:
                shutil.copy2(item, target)
            copied.append(item.name)
    return copied


def write_header(out: Path, args: argparse.Namespace, kit: Path,
                 opponents: dict[str, Path], eval_opponents: dict[str, Path],
                 started_wall: float) -> None:
    """Create ``progress.md`` with a short header if it does not exist yet."""
    path = out / "progress.md"
    if path.exists():
        return
    lines = ["# Student v2 distillation pipeline — progress", "",
             f"- started: {_iso(started_wall)}  kit: {kit}  out: {out}",
             f"- quick: {args.quick}  workers: {args.workers}",
             f"- datagen opponents ({len(opponents)}): {', '.join(opponents)}",
             f"- eval opponents ({len(eval_opponents)}): {', '.join(eval_opponents)}",
             f"- config: `{json.dumps(vars(args), sort_keys=True)}`", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def _append_progress(out: Path, text: str) -> None:
    with open(out / "progress.md", "a", encoding="utf-8") as handle:
        handle.write(text)


def collect_rounds(out: Path, args: argparse.Namespace) -> list[dict]:
    """Rebuild the per-round summary from the artefacts on disk."""
    timings = _read_json(out / "timings.json")
    timings = timings if isinstance(timings, dict) else {}
    rounds = []
    for k in range(args.dagger_rounds + 1):
        stage = _read_json(out / f"stage_r{k}.json") or {}
        metrics = _read_json(out / f"model_r{k}" / "metrics.json") or {}
        report = _read_json(out / f"eval_r{k}.json")
        student = (report.get("student") or {}) if isinstance(report, dict) else {}
        overall = student.get("overall") or {}
        train = None if not metrics else {
            "samples": metrics.get("samples"), "games": metrics.get("games"),
            "best_epoch": metrics.get("best_epoch"),
            "val_loss": metrics.get("best_val_loss"),
            "top1": metrics.get("val_top1"), "top3": metrics.get("val_top3"),
            "kl": metrics.get("val_kl"), "auc": metrics.get("val_auc")}
        evaluation = None if not student else {
            **{key: overall.get(key) for key in
               ("n", "wins", "win_rate", "wilson", "errors")},
            "opponents": student.get("opponents") or {}}
        beta = 1.0 if k == 0 else args.betas[min(k - 1, len(args.betas) - 1)]
        rounds.append({"round": k, "beta": beta, "games": stage.get("games"),
                       "samples": stage.get("samples"),
                       "datagen_win_rate": stage.get("win_rate"),
                       "seconds": stage.get("seconds"), "train": train,
                       "eval": evaluation, "elapsed_hours": timings.get(str(k))})
    return rounds


def _overall_rate(report) -> float | None:
    if not isinstance(report, dict):
        return None
    student = report.get("student") or {}
    overall = student.get("overall") or {}
    rate = overall.get("win_rate")
    return float(rate) if isinstance(rate, (int, float)) else None


def collect_candidates(out: Path, args: argparse.Namespace) -> list[dict]:
    """Every trained model with its round-level evaluation, rounds first."""
    candidates = []
    for k in range(args.dagger_rounds + 1):
        model_dir = out / f"model_r{k}"
        if not (model_dir / "student.npz").is_file():
            continue
        report = _read_json(out / f"eval_r{k}.json")
        candidates.append({
            "name": f"round {k}", "round": k, "model_dir": model_dir,
            "report": report if isinstance(report, dict) else None,
            "win_rate": _overall_rate(report)})
    final_dir = out / "model_final"
    if (final_dir / "student.npz").is_file():
        report = _read_json(out / "eval_model_final.json")
        candidates.append({
            "name": "final model", "round": None, "model_dir": final_dir,
            "report": report if isinstance(report, dict) else None,
            "win_rate": _overall_rate(report)})
    return candidates


def pick_candidate(candidates: list[dict]) -> dict | None:
    """Highest evaluated win rate; ties and unrated models go to the later one."""
    best, best_rate = None, -1.0
    for candidate in candidates:
        rate = candidate.get("win_rate")
        rate = float(rate) if isinstance(rate, (int, float)) else -1.0
        if rate >= best_rate:
            best, best_rate = candidate, rate
    return best


def write_summary(out: Path, args: argparse.Namespace, kit: Path,
                  opponents: dict[str, Path], eval_opponents: dict[str, Path],
                  started: float, started_wall: float, device: str) -> dict:
    """Rewrite ``summary.json`` from the artefacts currently on disk."""
    rounds = collect_rounds(out, args)
    candidates = collect_candidates(out, args)
    chosen = pick_candidate(candidates)
    final_dir, zip_path = out / "final", out / "final.zip"
    eval_final = _read_json(out / "eval_final.json")
    if not (isinstance(eval_final, dict)
            and chosen is not None
            and eval_final.get("candidate") == chosen["name"]):
        eval_final = None
    metrics_final = _read_json(out / "model_final" / "metrics.json")
    summary = {
        "kit": str(kit), "out": str(out), "quick": bool(args.quick),
        "started": _iso(started_wall), "elapsed_hours": round(_hours_since(started), 3),
        "device": device, "config": dict(vars(args)), "opponents": list(opponents),
        "eval_opponents": list(eval_opponents), "rounds": rounds,
        "final_model": None if not metrics_final else {
            "samples": metrics_final.get("samples"),
            "games": metrics_final.get("games"),
            "best_epoch": metrics_final.get("best_epoch"),
            "val_loss": metrics_final.get("best_val_loss"),
            "top1": metrics_final.get("val_top1"),
            "top3": metrics_final.get("val_top3"),
            "kl": metrics_final.get("val_kl")},
        "candidates": [
            {"name": candidate["name"], "win_rate": candidate["win_rate"],
             "n": ((candidate.get("report") or {}).get("student") or {})
                  .get("overall", {}).get("n")}
            for candidate in candidates],
        "chosen": None if chosen is None else chosen["name"],
        "final": {"dir": str(final_dir) if final_dir.is_dir() else None,
                  "zip": str(zip_path) if zip_path.is_file() else None,
                  "student_npz": (str(chosen["model_dir"] / "student.npz")
                                  if chosen is not None else None),
                  "candidate": None if chosen is None else chosen["name"],
                  "eval_final": eval_final}}
    _write_json(out / "summary.json", summary)
    return summary


def _eval_lines(overall: dict, opponents: dict) -> list[str]:
    lines = ["| opponent | n | win% | 95% CI |", "|---|---:|---:|---|"]
    for name, stat in opponents.items():
        if isinstance(stat, dict):
            lines.append(f"| {name} | {_text(stat.get('n'))} | "
                         f"{_pct(stat.get('win_rate'))} | {_ci(stat.get('wilson'))} |")
    lines.append(f"| **overall** | {_text(overall.get('n'))} | "
                 f"{_pct(overall.get('win_rate'))} | {_ci(overall.get('wilson'))} |")
    return lines


def _summary_table(rounds: list[dict], chosen: dict | None) -> str:
    lines = ["", f"## summary — {_iso(time.time())}", "",
             "| round | beta | games | samples | datagen win% | val loss | top1 | top3 "
             "| eval win% | 95% CI | n | hours |",
             "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|"]
    for entry in rounds:
        train, evaluation = entry.get("train") or {}, entry.get("eval") or {}
        lines.append(
            f"| {entry['round']} | {_num(entry.get('beta'), 2)} | "
            f"{_text(entry.get('games'))} | {_text(entry.get('samples'))} | "
            f"{_pct(entry.get('datagen_win_rate'))} | {_num(train.get('val_loss'))} | "
            f"{_pct(train.get('top1'))} | {_pct(train.get('top3'))} | "
            f"{_pct(evaluation.get('win_rate'))} | {_ci(evaluation.get('wilson'))} | "
            f"{_text(evaluation.get('n'))} | {_num(entry.get('elapsed_hours'), 2)} |")
    name = "n/a" if chosen is None else chosen["name"]
    lines += ["", f"Chosen model: {name}", ""]
    return "\n".join(lines) + "\n"


def maybe_final_eval(out: Path, args: argparse.Namespace, chosen: dict,
                     started: float, evaluate, *, teacher_dir: Path,
                     student_deck: Path, opponents: dict[str, Path]) -> dict | None:
    """Run (or reuse) the larger evaluation of the chosen model."""
    path = out / "eval_final.json"
    payload = _read_json(path)
    if (isinstance(payload, dict) and payload.get("candidate") == chosen["name"]
            and isinstance(payload.get("report"), dict)):
        _log(started, f"final: eval skipped (exists): {path}")
        return payload["report"]
    if not _time_left(started, args):
        _log(started, "final: eval skipped (time limit reached)")
        return None
    _log(started, f"== final — eval {chosen['name']} "
                  f"({args.final_eval_matches} matches/opponent) ==")
    report = _stage(f"final eval ({chosen['name']})", evaluate,
                    chosen["model_dir"] / "student.npz", teacher_dir=teacher_dir,
                    my_deck=student_deck, opp_decks=opponents,
                    matches=args.final_eval_matches, workers=args.workers,
                    seed=args.seed, include_teacher=False, out_json=None)
    if report is not None:
        _write_json(path, {"candidate": chosen["name"], "report": report})
    return report


def _candidate_marker(chosen: dict, final_eval: dict | None) -> str:
    """Identity of a bundle; a matching marker lets a re-run skip the rebuild."""
    has_final = "yes" if isinstance(final_eval, dict) else "no"
    return f"Candidate: {chosen['name']} final_eval: {has_final}"


def _readme_text(args: argparse.Namespace, chosen: dict, rounds: list[dict],
                 final_eval: dict | None) -> str:
    lines = ["Student v2 distillation bot", _candidate_marker(chosen, final_eval),
             f"Built: {_iso(time.time())}", "",
             "Config\n------", json.dumps(vars(args), indent=2, sort_keys=True), "",
             f"Chosen model: {chosen['name']}",
             "---------------------------"]
    evaluation = chosen.get("report")
    if isinstance(evaluation, dict):
        student = evaluation.get("student") or {}
        lines += _eval_lines(student.get("overall") or {},
                             student.get("opponents") or {})
    else:
        lines.append("no round-level evaluation available")
    lines += ["", "Round 0 shards are pure teacher play (behaviour cloning); later",
              "rounds mix teacher and student play (DAgger).  The final model is",
              "trained on all shards from the last round model."]
    if isinstance(final_eval, dict):
        student = final_eval.get("student") or {}
        lines += ["", f"Final evaluation ({args.final_eval_matches} matches/opponent)",
                  "-----------------------------------------------"]
        lines += _eval_lines(student.get("overall") or {},
                             student.get("opponents") or {})
    lines.append("")
    return "\n".join(lines)


def build_bundle(out: Path, kit: Path, args: argparse.Namespace, chosen: dict,
                 rounds: list[dict], final_eval: dict | None,
                 student_deck: Path) -> None:
    """Copy the chosen model and runtime files into ``final/`` and zip it."""
    final_dir, zip_path = out / "final", out / "final.zip"
    readme = final_dir / "README.txt"
    if zip_path.is_file() and readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="ignore")
        if _candidate_marker(chosen, final_eval) in text:
            print("final: up to date", flush=True)
            return
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    student = kit / "student"
    copies = {
        student / "tracker.py": final_dir / "tracker.py",
        student / "featurizer.py": final_dir / "featurizer.py",
        student / "policy_np.py": final_dir / "policy_np.py",
        student / "decide.py": final_dir / "decide.py",
        student / "cards.npz": final_dir / "cards.npz",
        kit / "student_bot" / "main.py": final_dir / "main.py",
        student_deck: final_dir / "deck.csv",
        chosen["model_dir"] / "student.npz": final_dir / "student.npz"}
    for source, target in copies.items():
        if not source.is_file():
            raise FileNotFoundError(f"missing bundle source: {source}")
        shutil.copy2(source, target)
    readme.write_text(_readme_text(args, chosen, rounds, final_eval),
                      encoding="utf-8")
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(out / "final"), "zip", root_dir=str(final_dir))
    print(f"final: {chosen['name']} -> {final_dir}, {zip_path}", flush=True)


def last_model_round(out: Path, args: argparse.Namespace) -> int | None:
    """Highest round index whose model files exist."""
    last = None
    for k in range(args.dagger_rounds + 1):
        model_dir = out / f"model_r{k}"
        if ((model_dir / "student.pt").is_file()
                and (model_dir / "student.npz").is_file()):
            last = k
    return last


def all_shards(out: Path, args: argparse.Namespace) -> list[Path]:
    return [out / f"shard_r{i}.npz" for i in range(args.dagger_rounds + 1)
            if i >= args.train_from_round and _nonempty(out / f"shard_r{i}.npz")]


def main(argv: list[str] | None = None) -> int:
    """Run the full pipeline; return 0 on success, 1 if no bundle was built."""
    started_wall, started = time.time(), time.perf_counter()
    args = parse_args(argv)
    args.betas = _parse_betas(args.betas)
    if args.quick:
        apply_quick(args)
        print(f"quick mode: {json.dumps(vars(args), sort_keys=True)}", flush=True)
    kit = Path(args.kit).expanduser().resolve()
    out = Path(args.out).expanduser().resolve()
    try:
        out.mkdir(parents=True, exist_ok=True)
        setup_paths(kit)
        opponents, eval_opponents, student_deck, teacher_dir = discover_kit(kit)
    except Exception as exc:  # noqa: BLE001 - setup errors are fatal and clear
        print(f"setup error: {exc}", file=sys.stderr, flush=True)
        return 1
    if args.quick:
        names = list(eval_opponents)[:QUICK_OPPONENTS]
        opponents = {name: opponents[name] for name in names}
        eval_opponents = {name: eval_opponents[name] for name in names}
    if args.resume_from:
        try:
            src = Path(args.resume_from).expanduser().resolve()
            copied = import_previous_run(src, out)
        except Exception as exc:  # noqa: BLE001 - a bad resume dir is fatal
            print(f"resume error: {exc}", file=sys.stderr, flush=True)
            return 1
        print(f"resume: copied {len(copied)} artefacts from {src}: {', '.join(copied)}",
              flush=True)
        if (out / "progress.md").is_file():
            _append_progress(out, f"\n## resumed — {_iso(started_wall)}\n"
                                  f"- from: {src}\n"
                                  f"- config: `{json.dumps(vars(args), sort_keys=True)}`\n")
    try:
        import torch
        from datagen import generate
        from evaluate import evaluate
        from train import train
    except Exception as exc:  # noqa: BLE001
        print(f"import error: {exc}", file=sys.stderr, flush=True)
        return 1
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gpu = f" ({torch.cuda.get_device_name(0)})" if device == "cuda" else ""
    print(f"device: {device}{gpu}", flush=True)
    print(f"pipeline: kit={kit} out={out} quick={args.quick} workers={args.workers}",
          flush=True)
    print(f"datagen opponents ({len(opponents)}): {', '.join(opponents)}", flush=True)
    print(f"eval opponents ({len(eval_opponents)}): {', '.join(eval_opponents)}",
          flush=True)
    write_header(out, args, kit, opponents, eval_opponents, started_wall)

    def report() -> None:
        try:
            write_summary(out, args, kit, opponents, eval_opponents, started,
                          started_wall, device)
        except Exception:  # noqa: BLE001 - reporting must never kill the run
            log_exception("summary")

    for k in range(args.dagger_rounds + 1):
        beta = 1.0 if k == 0 else args.betas[min(k - 1, len(args.betas) - 1)]
        games = args.round0_games if k == 0 else args.dagger_games
        epochs = args.epochs0 if k == 0 else args.epochs
        seed, label = args.seed * 100 + k, f"round {k}/{args.dagger_rounds}"
        shard, model_dir = out / f"shard_r{k}.npz", out / f"model_r{k}"
        eval_path = out / f"eval_r{k}.json"
        prev_npz = None if k == 0 else out / f"model_r{k - 1}" / "student.npz"
        prev_pt = None if k == 0 else out / f"model_r{k - 1}" / "student.pt"
        if prev_npz is not None and not _nonempty(prev_npz):
            _log(started, f"{label}: previous model missing ({prev_npz}); "
                          f"stopping rounds")
            break
        common = {"teacher_dir": teacher_dir, "my_deck": student_deck,
                  "opp_decks": opponents, "workers": args.workers, "seed": seed}
        weights = _parse_weights(args.opp_weights)
        unknown = sorted(set(weights) - set(opponents))
        if unknown:
            raise SystemExit(f"--opp-weights names unknown opponents: {unknown}")

        if _nonempty(shard):
            _log(started, f"{label}: datagen skipped (exists): {shard}")
        elif not _time_left(started, args):
            _log(started, f"{label}: time limit before datagen; stopping rounds")
            break
        else:
            _log(started, f"{label}: datagen start (beta={beta:.2f}, "
                          f"games={games}, {len(opponents)} opponents)")
            stats = _stage(f"{label} datagen", generate, shard, games=games,
                           beta=beta, student_npz=prev_npz, temp=0.0,
                           opp_weights=weights, **common)
            if stats is None:
                continue
            _write_json(out / f"stage_r{k}.json", {
                "round": k, "beta": beta, "games": stats.get("games"),
                "samples": stats.get("samples"), "win_rate": stats.get("win_rate"),
                "seconds": stats.get("seconds"), "errors": stats.get("errors"),
                "finished": True})
            _record(out, k, started, label, f"datagen (beta={beta:.2f})",
                    f"- games={_text(stats.get('games'))} "
                    f"samples={_text(stats.get('samples'))} "
                    f"win={_pct(stats.get('win_rate'))} "
                    f"({_num(stats.get('seconds'), 1)} s)")
            report()

        if (model_dir / "student.pt").is_file() and (model_dir / "student.npz").is_file():
            _log(started, f"{label}: train skipped (exists): "
                          f"{model_dir / 'student.pt'}")
        elif not _nonempty(shard):
            _log(started, f"{label}: train skipped (no shard): {shard}")
            continue
        else:
            shards = [out / f"shard_r{i}.npz" for i in range(k + 1)
                      if i >= args.train_from_round and _nonempty(out / f"shard_r{i}.npz")]
            _log(started, f"{label}: train start (epochs={epochs}, "
                          f"{len(shards)} shards)")
            metrics = _stage(f"{label} train", train, shards, model_dir,
                             epochs=epochs, batch=args.batch, lr=args.lr,
                             device=device, value_weight=0.25, init_state=prev_pt,
                             seed=seed, d=args.d, layers=args.layers)
            if metrics is None:
                continue
            _record(out, k, started, label, "train",
                    f"- samples={_text(metrics.get('samples'))} "
                    f"games={_text(metrics.get('games'))} "
                    f"best_epoch={_text(metrics.get('best_epoch'))} "
                    f"val_loss={_num(metrics.get('best_val_loss'))}\n"
                    f"- top1={_pct(metrics.get('val_top1'))} "
                    f"top3={_pct(metrics.get('val_top3'))} "
                    f"kl={_num(metrics.get('val_kl'))}")
            report()

        if isinstance(_read_json(eval_path), dict):
            _log(started, f"{label}: eval skipped (exists): {eval_path}")
        elif not _time_left(started, args):
            _log(started, f"{label}: time limit before eval; stopping rounds")
            break
        else:
            _log(started, f"{label}: eval start "
                          f"({args.eval_matches} matches/opponent)")
            result = _stage(f"{label} eval", evaluate, model_dir / "student.npz",
                            matches=args.eval_matches, include_teacher=False,
                            out_json=eval_path,
                            **{**common, "opp_decks": eval_opponents})
            if result is None:
                continue
            student = result.get("student") or {}
            _record(out, k, started, label,
                    f"eval ({args.eval_matches} matches/opponent)",
                    "\n" + "\n".join(_eval_lines(student.get("overall") or {},
                                                 student.get("opponents") or {})))
            report()

    _log(started, "== final step ==")
    rounds = collect_rounds(out, args)
    last_k = last_model_round(out, args)
    shards = all_shards(out, args)
    final_dir = out / "model_final"
    final_metrics = _read_json(final_dir / "metrics.json")
    if last_k is None:
        _log(started, "final: no trained model to bundle")
    elif (final_dir / "student.pt").is_file() and (final_dir / "student.npz").is_file():
        _log(started, f"final: train skipped (exists): {final_dir / 'student.pt'}")
    elif not shards:
        _log(started, "final: no shards for the final model")
    else:
        _log(started, f"final: train model_final on {len(shards)} shards from "
                      f"round {last_k} (epochs={args.final_epochs})")
        final_metrics = _stage(
            "final train", train, shards, final_dir,
            epochs=args.final_epochs, batch=args.batch, lr=args.lr,
            device=device, value_weight=0.25,
            init_state=out / f"model_r{last_k}" / "student.pt",
            seed=args.seed * 100 + 90, d=args.d, layers=args.layers)
        if final_metrics is not None:
            _record(out, "final", started, "final", "train",
                    f"- samples={_text(final_metrics.get('samples'))} "
                    f"games={_text(final_metrics.get('games'))} "
                    f"best_epoch={_text(final_metrics.get('best_epoch'))} "
                    f"val_loss={_num(final_metrics.get('best_val_loss'))}\n"
                    f"- top1={_pct(final_metrics.get('val_top1'))} "
                    f"top3={_pct(final_metrics.get('val_top3'))} "
                    f"kl={_num(final_metrics.get('val_kl'))}")
        report()

    eval_final_model_path = out / "eval_model_final.json"
    if (final_dir / "student.npz").is_file() and not isinstance(
            _read_json(eval_final_model_path), dict):
        if _time_left(started, args):
            _log(started, "final: eval model_final "
                          f"({args.eval_matches} matches/opponent)")
            result = _stage("final model eval", evaluate,
                            final_dir / "student.npz",
                            matches=args.eval_matches, include_teacher=False,
                            out_json=eval_final_model_path,
                            teacher_dir=teacher_dir, my_deck=student_deck,
                            opp_decks=eval_opponents, workers=args.workers,
                            seed=args.seed + 900)
        else:
            _log(started, "final: model_final eval skipped (time limit reached)")

    candidates = collect_candidates(out, args)
    chosen = pick_candidate(candidates)
    final_eval, ok = None, chosen is not None
    if chosen is None:
        _log(started, "final: no trained model to bundle")
    else:
        _log(started, f"final: chosen {chosen['name']} "
                      f"(round eval {_pct(chosen.get('win_rate'))})")
        final_eval = maybe_final_eval(out, args, chosen, started, evaluate,
                                      teacher_dir=teacher_dir,
                                      student_deck=student_deck,
                                      opponents=eval_opponents)
        try:
            build_bundle(out, kit, args, chosen, rounds, final_eval,
                         student_deck)
        except Exception:  # noqa: BLE001
            log_exception("final bundle")
            ok = False
    _append_progress(out, _summary_table(rounds, chosen))
    report()
    _log(started, f"done: exit={0 if ok else 1}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
