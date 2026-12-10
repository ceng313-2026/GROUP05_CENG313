"""Unattended, resumable student-distillation pipeline for a Kaggle GPU box.

Round 0 is behaviour cloning; rounds 1..N are DAgger (generate -> train ->
evaluate).  Artefacts on disk decide what runs, so a session that hits the
12 h cap resumes with the same command; the final step picks the best round,
evaluates it when time allows and writes ``final/`` + ``final.zip``.

torch and the student library are imported inside ``main`` so the process
pools in ``datagen``/``evaluate`` can use ``spawn`` from this entry point.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

DEFAULT_BETAS = "0.5,0.3,0.1,0.0"
QUICK_BETAS = (0.5, 0.0)
QUICK_OPPONENTS = 2
GUARD_HOURS = 0.75


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Build the argument parser; defaults are the full Kaggle-run sizes."""
    parser = argparse.ArgumentParser(
        description="Behaviour cloning + DAgger student distillation with resume.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--kit", required=True, help="kit directory")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--betas", default=DEFAULT_BETAS,
                        help="betas per DAgger round, comma separated")
    for name, kind, default, text in (
            ("--round0-games", int, 4000, "round-0 games"),
            ("--dagger-rounds", int, 4, "DAgger rounds"),
            ("--dagger-games", int, 1500, "games per DAgger round"),
            ("--epochs0", int, 8, "round-0 epochs"),
            ("--epochs", int, 4, "DAgger-round epochs"),
            ("--batch", int, 1024, "batch size"),
            ("--lr", float, 1e-3, "learning rate"),
            ("--hidden", int, 128, "hidden width"),
            ("--eval-matches", int, 20, "matches per opponent per round"),
            ("--final-eval-matches", int, 50, "matches per opponent, final eval"),
            ("--workers", int, os.cpu_count() or 1, "pool workers"),
            ("--time-limit-hours", float, 11.0, "wall-clock budget"),
            ("--seed", int, 0, "base seed")):
        parser.add_argument(name, type=kind, default=default, help=text)
    parser.add_argument("--quick", action="store_true", help="tiny smoke-run sizes")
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


def apply_quick(args: argparse.Namespace) -> None:
    """Shrink every size knob so a smoke run finishes in minutes."""
    args.round0_games, args.dagger_rounds, args.dagger_games = 16, 2, 8
    args.betas, args.epochs0, args.epochs = list(QUICK_BETAS), 1, 1
    args.batch, args.eval_matches, args.final_eval_matches = 256, 2, 2


def setup_paths(kit: Path) -> None:
    """Put the kit's student package, tools and vendor dirs first on sys.path."""
    student = kit / "student"
    if not student.is_dir():
        raise FileNotFoundError(f"kit is missing the student package: {student}")
    for path in (kit / "vendor", kit / "tools", student):
        if path.is_dir() and str(path) not in sys.path:
            sys.path.insert(0, str(path))


def discover_kit(kit: Path) -> tuple[dict[str, Path], Path, Path]:
    """Return ``(opponents, student_deck, teacher_dir)`` from the kit layout."""
    decks = kit / "decks"
    if not decks.is_dir():
        raise FileNotFoundError(f"kit is missing the decks directory: {decks}")
    student_deck = decks / "student_dragapult.csv"
    if not student_deck.is_file():
        raise FileNotFoundError(f"missing student deck: {student_deck}")
    opponents = {p.stem[4:]: p for p in sorted(decks.glob("opp_*.csv"))}
    if not opponents:
        raise FileNotFoundError(f"no opponent decks (opp_*.csv) in {decks}")
    teacher = kit / "teacher"
    if not teacher.is_dir():
        raise FileNotFoundError(f"kit is missing the teacher bundle: {teacher}")
    return opponents, student_deck, teacher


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


def _record(out: Path, k: int, started: float, label: str, title: str,
            body: str) -> None:
    """Persist the round timing and append one progress block."""
    hours = _hours_since(started)
    try:
        timings = _read_json(out / "timings.json")
        timings = timings if isinstance(timings, dict) else {}
        timings[str(k)] = round(hours, 3)
        _write_json(out / "timings.json", timings)
    except OSError:
        pass
    _append_progress(out, f"\n## {label} — {title}\n{body}\n- elapsed: {hours:.2f} h\n")


RESUME_GLOBS = ("shard_r*.npz", "stage_r*.json", "eval_r*.json", "model_r*",
                "timings.json", "progress.md")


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
                 opponents: dict[str, Path], started_wall: float) -> None:
    """Create ``progress.md`` with a short header if it does not exist yet."""
    path = out / "progress.md"
    if path.exists():
        return
    lines = ["# Student distillation pipeline — progress", "",
             f"- started: {_iso(started_wall)}  kit: {kit}  out: {out}",
             f"- quick: {args.quick}  workers: {args.workers}",
             f"- opponents: {', '.join(opponents)}",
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
            "auc": metrics.get("val_auc")}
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


def pick_best(out: Path, rounds: list[dict]) -> int | None:
    """Highest eval win rate among trained rounds; ties go to the later round."""
    best, best_rate, last_model = None, -1.0, None
    for entry in rounds:
        k = entry["round"]
        model = out / f"model_r{k}"
        has_model = (model / "student.pt").is_file() and (model / "student.npz").is_file()
        if has_model:
            last_model = k
        rate = (entry["eval"] or {}).get("win_rate")
        if has_model and isinstance(rate, (int, float)) and float(rate) >= best_rate:
            best, best_rate = k, float(rate)
    return best if best is not None else last_model


def write_summary(out: Path, args: argparse.Namespace, kit: Path,
                  opponents: dict[str, Path], started: float,
                  started_wall: float, device: str) -> dict:
    """Rewrite ``summary.json`` from the artefacts currently on disk."""
    rounds = collect_rounds(out, args)
    best = pick_best(out, rounds)
    final_dir, zip_path = out / "final", out / "final.zip"
    candidate = out / f"model_r{best}" / "student.npz" if best is not None else None
    model_npz = str(candidate) if candidate and candidate.is_file() else None
    eval_final = _read_json(out / "eval_final.json")
    if not (isinstance(eval_final, dict) and eval_final.get("round") == best):
        eval_final = None
    summary = {
        "kit": str(kit), "out": str(out), "quick": bool(args.quick),
        "started": _iso(started_wall), "elapsed_hours": round(_hours_since(started), 3),
        "device": device, "config": dict(vars(args)), "opponents": list(opponents),
        "rounds": rounds, "best_round": best,
        "final": {"dir": str(final_dir) if final_dir.is_dir() else None,
                  "zip": str(zip_path) if zip_path.is_file() else None,
                  "student_npz": model_npz, "eval_final": eval_final}}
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


def _summary_table(rounds: list[dict], best: int | None) -> str:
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
    lines += ["", f"Best round: {best if best is not None else 'n/a'}", ""]
    return "\n".join(lines) + "\n"


def maybe_final_eval(out: Path, args: argparse.Namespace, best: int, started: float,
                     evaluate, *, teacher_dir: Path, student_deck: Path,
                     opponents: dict[str, Path]) -> dict | None:
    """Run (or reuse) the larger evaluation of the winning round."""
    path = out / "eval_final.json"
    payload = _read_json(path)
    if (isinstance(payload, dict) and payload.get("round") == best
            and isinstance(payload.get("report"), dict)):
        print(f"final: eval skipped (exists): {path}", flush=True)
        return payload["report"]
    if not _time_left(started, args):
        print("final: eval skipped (time limit reached)", flush=True)
        return None
    print(f"== final — eval round {best} ({args.final_eval_matches} matches/opponent) ==",
          flush=True)
    report = _stage(f"final eval (round {best})", evaluate,
                    out / f"model_r{best}" / "student.npz", teacher_dir=teacher_dir,
                    my_deck=student_deck, opp_decks=opponents,
                    matches=args.final_eval_matches, workers=args.workers,
                    seed=args.seed, include_teacher=False, out_json=None)
    if report is not None:
        _write_json(path, {"round": best, "report": report})
    return report


def _bundle_marker(best: int, final_eval: dict | None) -> str:
    """Identity of a bundle; a matching marker lets a re-run skip the rebuild."""
    has_final = "yes" if isinstance(final_eval, dict) else "no"
    return f"Round: {best} final_eval: {has_final}"


def _readme_text(args: argparse.Namespace, best: int, rounds: list[dict],
                 final_eval: dict | None) -> str:
    evaluation = rounds[best].get("eval") if 0 <= best < len(rounds) else None
    lines = ["Student distillation bot", _bundle_marker(best, final_eval),
             f"Built: {_iso(time.time())}", "",
             "Config\n------", json.dumps(vars(args), indent=2, sort_keys=True), "",
             f"Round-{best} evaluation (BO3, {args.eval_matches} matches/opponent)",
             "---------------------------------------------------------------"]
    if isinstance(evaluation, dict):
        lines += _eval_lines(evaluation, evaluation.get("opponents") or {})
    else:
        lines.append("no round evaluation available")
    lines += ["", "Round 0 shards are pure teacher play (behaviour cloning); later",
              "rounds mix teacher and student play (DAgger)."]
    if isinstance(final_eval, dict):
        student = final_eval.get("student") or {}
        lines += ["", f"Final evaluation ({args.final_eval_matches} matches/opponent)",
                  "-----------------------------------------------"]
        lines += _eval_lines(student.get("overall") or {},
                             student.get("opponents") or {})
    lines.append("")
    return "\n".join(lines)


def build_bundle(out: Path, kit: Path, args: argparse.Namespace, best: int,
                 rounds: list[dict], final_eval: dict | None,
                 student_deck: Path) -> None:
    """Copy the winning model and runtime files into ``final/`` and zip it."""
    final_dir, zip_path = out / "final", out / "final.zip"
    readme = final_dir / "README.txt"
    if zip_path.is_file() and readme.is_file():
        text = readme.read_text(encoding="utf-8", errors="ignore")
        if _bundle_marker(best, final_eval) in text:
            print("final: up to date", flush=True)
            return
    if final_dir.exists():
        shutil.rmtree(final_dir)
    final_dir.mkdir(parents=True, exist_ok=True)
    copies = {
        kit / "student" / "featurizer.py": final_dir / "featurizer.py",
        kit / "student" / "policy_np.py": final_dir / "policy_np.py",
        kit / "student" / "decide.py": final_dir / "decide.py",
        kit / "student_bot" / "main.py": final_dir / "main.py",
        student_deck: final_dir / "deck.csv",
        out / f"model_r{best}" / "student.npz": final_dir / "student.npz"}
    for source, target in copies.items():
        if not source.is_file():
            raise FileNotFoundError(f"missing bundle source: {source}")
        shutil.copy2(source, target)
    readme.write_text(_readme_text(args, best, rounds, final_eval), encoding="utf-8")
    if zip_path.exists():
        zip_path.unlink()
    shutil.make_archive(str(out / "final"), "zip", root_dir=str(final_dir))
    print(f"final: round {best} -> {final_dir}, {zip_path}", flush=True)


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
        opponents, student_deck, teacher_dir = discover_kit(kit)
    except Exception as exc:  # noqa: BLE001 - setup errors are fatal and clear
        print(f"setup error: {exc}", file=sys.stderr, flush=True)
        return 1
    if args.quick:
        opponents = dict(list(opponents.items())[:QUICK_OPPONENTS])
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
    print(f"opponents ({len(opponents)}): {', '.join(opponents)}", flush=True)
    write_header(out, args, kit, opponents, started_wall)

    def report() -> None:
        try:
            write_summary(out, args, kit, opponents, started, started_wall, device)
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
            print(f"{label}: previous model missing ({prev_npz}); stopping rounds",
                  flush=True)
            break
        common = {"teacher_dir": teacher_dir, "my_deck": student_deck,
                  "opp_decks": opponents, "workers": args.workers, "seed": seed}

        if _nonempty(shard):
            print(f"{label}: datagen skipped (exists): {shard}", flush=True)
        elif not _time_left(started, args):
            print(f"{label}: time limit before datagen; stopping rounds", flush=True)
            break
        else:
            stats = _stage(f"{label} datagen", generate, shard, games=games,
                           beta=beta, student_npz=prev_npz, temp=0.0, **common)
            if stats is None:
                continue
            _write_json(out / f"stage_r{k}.json", {
                "round": k, "beta": beta, "games": stats.get("games"),
                "samples": stats.get("samples"), "win_rate": stats.get("win_rate"),
                "seconds": stats.get("seconds"), "finished": True})
            _record(out, k, started, label, f"datagen (beta={beta:.2f})",
                    f"- games={_text(stats.get('games'))} "
                    f"samples={_text(stats.get('samples'))} "
                    f"win={_pct(stats.get('win_rate'))} "
                    f"({_num(stats.get('seconds'), 1)} s)")
            report()

        if (model_dir / "student.pt").is_file() and (model_dir / "student.npz").is_file():
            print(f"{label}: train skipped (exists): {model_dir / 'student.pt'}",
                  flush=True)
        elif not _nonempty(shard):
            print(f"{label}: train skipped (no shard): {shard}", flush=True)
            continue
        else:
            shards = [out / f"shard_r{i}.npz" for i in range(k + 1)
                      if _nonempty(out / f"shard_r{i}.npz")]
            metrics = _stage(f"{label} train", train, shards, model_dir,
                             epochs=epochs, batch=args.batch, lr=args.lr,
                             device=device, value_weight=0.5, init_state=prev_pt,
                             seed=seed, hidden=args.hidden)
            if metrics is None:
                continue
            _record(out, k, started, label, "train",
                    f"- samples={_text(metrics.get('samples'))} "
                    f"games={_text(metrics.get('games'))} "
                    f"best_epoch={_text(metrics.get('best_epoch'))} "
                    f"val_loss={_num(metrics.get('best_val_loss'))}\n"
                    f"- top1={_pct(metrics.get('val_top1'))} "
                    f"top3={_pct(metrics.get('val_top3'))}")
            report()

        if isinstance(_read_json(eval_path), dict):
            print(f"{label}: eval skipped (exists): {eval_path}", flush=True)
        elif not _time_left(started, args):
            print(f"{label}: time limit before eval; stopping rounds", flush=True)
            break
        else:
            result = _stage(f"{label} eval", evaluate, model_dir / "student.npz",
                            matches=args.eval_matches, include_teacher=False,
                            out_json=eval_path, **common)
            if result is None:
                continue
            student = result.get("student") or {}
            _record(out, k, started, label,
                    f"eval ({args.eval_matches} matches/opponent)",
                    "\n" + "\n".join(_eval_lines(student.get("overall") or {},
                                                 student.get("opponents") or {})))
            report()

    print("== final step ==", flush=True)
    rounds = collect_rounds(out, args)
    best = pick_best(out, rounds)
    final_eval, ok = None, best is not None
    if best is None:
        print("final: no trained model to bundle", flush=True)
    else:
        final_eval = maybe_final_eval(out, args, best, started, evaluate,
                                      teacher_dir=teacher_dir,
                                      student_deck=student_deck, opponents=opponents)
        try:
            build_bundle(out, kit, args, best, rounds, final_eval, student_deck)
        except Exception:  # noqa: BLE001
            log_exception("final bundle")
            ok = False
    _append_progress(out, _summary_table(rounds, best))
    report()
    print(f"done: elapsed {_hours_since(started):.2f} h, exit={0 if ok else 1}",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
