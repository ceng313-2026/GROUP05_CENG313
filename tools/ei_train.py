#!/usr/bin/env python3
"""Offline expert iteration for the PPO token transformer.

Runs in the CUDA environment (``C:\\Users\\Fariz\\ptcg_work\\gpuenv``) and
fine-tunes a copy of the shipped 5M-parameter policy on the rows collected
by ``tools/ei_collect.py``. The card tables (id embeddings + CardVec MLPs)
are frozen exactly as in inference, and a second frozen copy of the initial
model is kept as the reference policy pi_old for the KL anchor.

Per-row loss (one forward pass over the 10944-float row):

    AWR     A_t from --adv (gamma = 1):
              mc   A_t = R - v_t
              gae  delta_t = v_{t+1} - v_t  (t < T-1),
                   delta_{T-1} = R - v_{T-1},
                   A_t = sum_k lambda^k delta_{t+k}   (backward recursion)
            A_t is divided by the train-set advantage std if --adv-norm,
            then w = clamp(exp(A / beta), max=w_max) * opp-weight.
            loss_awr = w * CE(logits, action)          (result != 0 only)
    Search  kind==1 rows: CE(logits, search action)
            (--search-soft: softmax(cand_mean / tau) over the candidates)
    Anchor  KL(pi_old || pi_new) on every row
    Value   MSE(forward_eval value, result)            (result != 0 only)

Advantages are computed once per game at index time from the recorded fp32
value column in decision order and kept next to the rows; they cost no extra
forward pass. Game rows are assumed to be in decision order (as written by
the recorder).

Memory: the 10944-float rows stay float16 in RAM and are loaded lazily. Only
an index of (file, n_rows) plus the per-row advantages is built up front,
then whole game files are read in shuffled order into a rolling buffer of
--buffer-games games. Rows are shuffled inside the buffer and cast to
float32 one batch at a time, so a ~6000-game (~10 GB) dataset streams well
under 16 GB of RAM. Validation games (--val-frac of the files) are streamed
the same way.

The best validation checkpoint is written as a state_dict with the same
keys/dtypes as the original model.pt, into a fresh copy of
``bots/kassadin`` (greedy main.py / deck / data / ptcg / cg). It is then
loaded by SearchAgent with the repo's CPU python and exercised in arena
against ``bots/kassadin`` for two games. --save-every-epoch also exports
each epoch's state_dict (same key/dtype check) as DIR/epoch_XX.pt.

Examples
--------
    # tiny end-to-end check
    python tools/ei_train.py --data data/ei/tiny \\
        --out-bundle bots/ei_smoke --epochs 1 --adv gae

    # upweight losses against a specific opponent deck
    python tools/ei_train.py --data data/ei/tiny \\
        --out-bundle bots/ei_round1 --epochs 2 \\
        --opp-weight alakazam_1074=1.5 --save-every-epoch runs/ei_round1

    # a real improvement pass
    python tools/ei_train.py --data data/ei/run1 data/ei/run2 \\
        --out-bundle bots/ei_round2 --epochs 6 --search-soft \\
        --lambda-s 1.0 --kl-coef 0.5 --value-coef 0.1
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
sys.path.insert(0, str(TOOLS))

import ei_common as ei

DEFAULT_MODEL = ROOT / "bots" / "kassadin" / "model.pt"
DEFAULT_BASE = ROOT / "bots" / "ppo_public"
DEFAULT_SRC_BUNDLE = ROOT / "bots" / "kassadin"

FROZEN_TABLE_PREFIXES = (
    "card_id_emb.", "attack_id_emb.", "skill_id_emb.",
    "attack_mlp.", "skill_mlp.", "card_mlp.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune a PTCGTransformer checkpoint on EI rows",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--data", nargs="+", type=Path, required=True,
                        help="one or more dirs (recursively scanned) or npz "
                             "files from tools/ei_collect.py")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL,
                        help="checkpoint to start from (pi_old)")
    parser.add_argument("--base", type=Path, default=DEFAULT_BASE,
                        help="bundle whose ptcg/cg/data modules are imported")
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--out-bundle", type=Path, required=True,
                        help="new bot bundle (copy of bots/kassadin + model.pt)")
    parser.add_argument("--overwrite", action="store_true",
                        help="replace --out-bundle if it already exists")

    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--val-frac", type=float, default=0.1,
                        help="fraction of game files held out (by file)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto",
                        help="auto | cpu | cuda | cuda:1 ...")
    parser.add_argument("--max-games", type=int, default=0,
                        help="cap the indexed game files (0 = all); the cap is "
                             "drawn from the --seed shuffle, useful for quick "
                             "runs")
    parser.add_argument("--buffer-games", type=int, default=256,
                        help="whole game files kept in RAM while streaming "
                             "(rows stay fp16; default 256)")
    parser.add_argument("--log-every", type=int, default=20,
                        help="print rows/s progress every N train batches "
                             "(0 = quiet)")

    parser.add_argument("--adv", choices=("mc", "gae"), default="gae",
                        help="advantage estimator (default gae, gamma = 1)")
    parser.add_argument("--gae-lambda", type=float, default=0.9,
                        help="GAE lambda for --adv gae (default 0.9)")
    parser.add_argument("--adv-norm", dest="adv_norm", action="store_true",
                        default=True,
                        help="divide advantages by the train-set std before "
                             "the AWR weight (default on, no mean shift)")
    parser.add_argument("--no-adv-norm", dest="adv_norm",
                        action="store_false")
    parser.add_argument("--opp-weight", action="append", default=[],
                        metavar="NAME=W",
                        help="multiply the AWR loss weight of rows whose "
                             "npz opp_deck matches NAME (case-insensitive, "
                             "repeatable); default 1.0 for every opponent")

    parser.add_argument("--beta", type=float, default=1.0,
                        help="AWR temperature: w = clamp(exp(A/beta), max=w_max)")
    parser.add_argument("--w-max", type=float, default=5.0)
    parser.add_argument("--lambda-s", type=float, default=1.0,
                        help="weight of the searched-decision CE term")
    parser.add_argument("--search-soft", action="store_true",
                        help="use softmax(cand_mean / tau) as the search target")
    parser.add_argument("--tau", type=float, default=0.1,
                        help="temperature for --search-soft")
    parser.add_argument("--kl-coef", type=float, default=0.5)
    parser.add_argument("--value-coef", type=float, default=0.1)
    parser.add_argument("--save-every-epoch", type=Path, default=None,
                        metavar="DIR",
                        help="also export each epoch's state_dict as "
                             "DIR/epoch_XX.pt (same key/dtype check)")

    parser.add_argument("--verify", dest="verify", action="store_true",
                        default=True)
    parser.add_argument("--no-verify", dest="verify", action="store_false")
    parser.add_argument("--cpu-python", default=os.environ.get(
        "EI_CPU_PYTHON", "python"),
        help="interpreter used for the SearchAgent load + arena check")
    parser.add_argument("--verify-timeout", type=float, default=900.0)
    return parser.parse_args()


def parse_opp_weights(items: list[str]) -> dict[str, float]:
    """NAME=W pairs -> {casefolded name: W}."""
    weights: dict[str, float] = {}
    for item in items:
        name, sep, raw = item.partition("=")
        name = name.strip()
        if not sep or not name:
            raise SystemExit(f"--opp-weight {item!r}: expected NAME=W")
        try:
            value = float(raw)
        except ValueError:
            raise SystemExit(f"--opp-weight {item!r}: W is not a number")
        if not math.isfinite(value) or value < 0:
            raise SystemExit(f"--opp-weight {item!r}: W must be >= 0")
        key = name.casefold()
        if key in weights and weights[key] != value:
            raise SystemExit(f"--opp-weight {name!r} given twice with "
                             "different values")
        weights[key] = value
    return weights


def find_npz(data_dirs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for entry in data_dirs:
        entry = entry.resolve()
        if entry.is_file() and entry.suffix == ".npz":
            found.append(entry)
        elif entry.is_dir():
            found.extend(sorted(entry.rglob("*.npz")))
        else:
            print(f"warning: --data {entry} is not a dir/file; skipped")
    seen = set()
    unique = []
    for path in found:
        key = path.resolve()
        if key not in seen:
            seen.add(key)
            unique.append(path)
    return unique


def _npy_shape(path: Path, member: str) -> tuple[int, ...]:
    """Array shape from an npz member header, without reading its data."""
    with zipfile.ZipFile(path) as zf, zf.open(member) as fp:
        version = np.lib.format.read_magic(fp)
        if version == (1, 0):
            shape, _, _ = np.lib.format.read_array_header_1_0(fp)
        elif version == (2, 0):
            shape, _, _ = np.lib.format.read_array_header_2_0(fp)
        else:
            raise ValueError(f"unsupported npy version {version}")
    return tuple(int(x) for x in shape)


def _npz_str(z, key: str) -> str:
    if key not in z.files:
        return ""
    value = np.asarray(z[key]).reshape(-1)
    if value.size == 0:
        return ""
    item = value[0]
    if isinstance(item, bytes):
        return item.decode("utf-8", "replace")
    return str(item)


def read_meta(path: Path) -> dict:
    """Cheap per-file index entry; never loads the 10944-wide rows."""
    shape = _npy_shape(path, "rows.npy")
    if len(shape) != 2 or shape[1] != ei.OBS_SIZE:
        raise ValueError(f"rows shape {shape}, expected (N, {ei.OBS_SIZE})")
    n_rows = int(shape[0])
    with np.load(path, allow_pickle=False) as z:
        if "value" not in z.files:
            raise ValueError("missing fields ['value']")
        value = np.asarray(z["value"], dtype=np.float32).reshape(-1)
        if value.shape[0] != n_rows:
            raise ValueError(f"value length {value.shape[0]} != {n_rows}")
        result = int(np.asarray(z["result"]).reshape(-1)[0])
        if result not in ei.RESULT_VALUES:
            raise ValueError(f"result {result} not in {ei.RESULT_VALUES}")
        opp = _npz_str(z, "opp_deck")
        searched = (int((np.asarray(z["kind"]).reshape(-1) == 1).sum())
                    if "kind" in z.files else 0)
    return {
        "path": path,
        "n_rows": n_rows,
        "value": value,
        "result": result,
        "opp": opp,
        "searched": searched,
    }


def compute_advantages(value: np.ndarray, result: int, mode: str,
                       lam: float) -> np.ndarray:
    """Per-game advantage, rows are in decision order (gamma = 1)."""
    v = np.asarray(value, dtype=np.float32).reshape(-1)
    n = v.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if mode == "mc":
        return (float(result) - v).astype(np.float32, copy=False)
    delta = np.empty_like(v)
    if n > 1:
        delta[:-1] = v[1:] - v[:-1]
    delta[-1] = float(result) - v[-1]
    # A_t = sum_k lam^k delta_{t+k} is a correlation with the causal kernel
    # lam^0..lam^{T-1}; convolving the reversed deltas gives A_t at index
    # T-1-t in one vectorized numpy call (no Python per-step recursion).
    kernel = lam ** np.arange(n, dtype=np.float64)
    adv = np.convolve(delta[::-1].astype(np.float64), kernel)[:n][::-1]
    return adv.astype(np.float32, copy=False)


def iter_batches(metas: list[dict], order: list[int], adv_scale: float,
                 batch_size: int, buffer_games: int, rng, device):
    """Stream shuffled batches from whole game files in a rolling buffer."""
    for start in range(0, len(order), buffer_games):
        chunk = order[start:start + buffer_games]
        games: list[dict] = []
        pairs: list[tuple[int, int]] = []
        for mi in chunk:
            meta = metas[mi]
            try:
                game = ei.load_game(meta["path"])
            except (OSError, ValueError, EOFError, zipfile.BadZipFile) as exc:
                print(f"warning: skipped {meta['path']}: {exc}")
                continue
            n = int(game["rows"].shape[0])
            if n != meta["n_rows"] or game["result"] != meta["result"]:
                print(f"warning: {meta['path']} changed on disk; skipped")
                continue
            adv = meta["adv"]
            game["adv"] = (adv if adv_scale == 1.0
                           else (adv * np.float32(adv_scale))
                           .astype(np.float32, copy=False))
            game["opp_w"] = meta["opp_w"]
            gi = len(games)
            games.append(game)
            pairs.extend((gi, ri) for ri in range(n))
        if rng is not None:
            rng.shuffle(pairs)
        for bstart in range(0, len(pairs), batch_size):
            block = pairs[bstart:bstart + batch_size]
            if block:
                yield make_batch(games, block, device)
        del games, pairs


def make_batch(games: list[dict], pairs: list[tuple[int, int]],
               device) -> dict:
    import torch
    rows = np.stack([games[g]["rows"][r] for g, r in pairs]).astype(
        np.float32, copy=False)
    action = np.asarray([games[g]["action"][r] for g, r in pairs],
                        dtype=np.int64)
    value = np.asarray([games[g]["value"][r] for g, r in pairs],
                       dtype=np.float32)
    kind = np.asarray([games[g]["kind"][r] for g, r in pairs],
                      dtype=np.int64)
    cands = np.asarray([games[g]["cands"][r] for g, r in pairs],
                       dtype=np.int64)
    cand_mean = np.asarray([games[g]["cand_mean"][r] for g, r in pairs],
                           dtype=np.float32)
    result = np.asarray([games[g]["result"] for g, _ in pairs],
                        dtype=np.int64)
    adv = np.asarray([games[g]["adv"][r] for g, r in pairs],
                     dtype=np.float32)
    opp_w = np.asarray([games[g]["opp_w"] for g, _ in pairs],
                       dtype=np.float32)
    return {
        "rows": torch.from_numpy(rows).to(device),
        "action": torch.from_numpy(action).to(device),
        "value": torch.from_numpy(value).to(device),
        "kind": torch.from_numpy(kind).to(device),
        "cands": torch.from_numpy(cands).to(device),
        "cand_mean": torch.from_numpy(cand_mean).to(device),
        "result": torch.from_numpy(result).to(device),
        "adv": torch.from_numpy(adv).to(device),
        "opp_w": torch.from_numpy(opp_w).to(device),
    }


def compute_losses(model, ref, batch, cfg, mask_a: int, mask_b: int) -> dict:
    import torch
    import torch.nn.functional as F

    rows = batch["rows"]
    logits, value = model(rows)
    logits = logits.float()
    value = value.squeeze(-1).float()
    legal = rows[:, mask_a:mask_b] > 0.5
    raw_action = batch["action"]
    action = raw_action.clamp(0, cfg["max_options"] - 1)
    act_ok = ((raw_action >= 0) & (raw_action < cfg["max_options"])
              & legal.gather(1, action.unsqueeze(1)).squeeze(1))
    ce = F.cross_entropy(logits, action, reduction="none")
    logp = F.log_softmax(logits, dim=-1)

    result = batch["result"]
    has_result = result != 0

    # ---- advantage-weighted regression (A is precomputed per game)
    adv = batch["adv"].float()
    w = torch.exp(adv / cfg["beta"]).clamp(max=cfg["w_max"])
    w = w * batch["opp_w"].float()
    awr_mask = has_result & act_ok
    awr_num = (w * ce * awr_mask).sum()
    awr_den = (w * awr_mask).sum()
    loss_awr = torch.where(
        awr_den > 0, awr_num / awr_den.clamp(min=1e-8),
        logits.new_zeros(()))

    # ---- searched-decision term (kind == 1)
    search = batch["kind"] == 1
    if cfg["search_soft"]:
        cands = batch["cands"].clamp(0, cfg["max_options"] - 1)
        cand_ok = (batch["cands"] >= 0) & (batch["cand_mean"] > -8.0)
        cand_legal = legal.gather(1, cands)
        valid = cand_ok & cand_legal
        weights = torch.softmax(
            batch["cand_mean"].float().masked_fill(~valid, -1e9)
            / cfg["tau"], dim=-1)
        gathered = logp.gather(1, cands)
        soft = -(weights * gathered.masked_fill(~valid, 0.0)).sum(-1)
        n_valid = valid.sum(-1)
        soft = torch.where(n_valid > 0, soft, ce)
        s_ok = search & ((n_valid > 0) | act_ok)
        loss_search = (soft * s_ok).sum() / s_ok.sum().clamp(min=1)
    else:
        s_ok = search & act_ok
        loss_search = (ce * s_ok).sum() / s_ok.sum().clamp(min=1)

    # ---- KL(pi_old || pi_new)
    with torch.no_grad():
        ref_logits = ref.forward_policy(rows)
        ref_logq = F.log_softmax(ref_logits.float(), dim=-1)
    kl = (ref_logq.exp() * (ref_logq - logp)).sum(-1)
    loss_kl = kl.mean()

    # ---- value regression
    v_loss = F.mse_loss(value, result.float(), reduction="none")
    v_ok = has_result
    loss_value = (v_loss * v_ok).sum() / v_ok.sum().clamp(min=1)

    # ---- diagnostics (no extra forwards)
    with torch.no_grad():
        pred = logits.argmax(-1)
        top1 = (pred == action) & act_ok
        changed = pred != ref_logits.argmax(-1)
    n = rows.shape[0]
    return {
        "total": (loss_awr + cfg["lambda_s"] * loss_search
                  + cfg["kl_coef"] * loss_kl
                  + cfg["value_coef"] * loss_value),
        "awr": loss_awr.detach(), "search": loss_search.detach(),
        "kl": loss_kl.detach(), "value": loss_value.detach(),
        "n": n,
        "top1": int(top1.sum()), "top1_n": int(act_ok.sum()),
        "changed": int(changed.sum()),
        "result_pos": int((result == 1).sum()),
        "result_neg": int((result == -1).sum()),
        "result_zero": int((result == 0).sum()),
        "act_bad": int((~act_ok).sum()),
        "search_rows": int(search.sum()),
    }


def evaluate(model, ref, metas, order, adv_scale, cfg, mask_a, mask_b,
             device, batch_size, buffer_games) -> dict:
    import torch
    acc = Counter()
    sums = {k: 0.0 for k in ("total", "awr", "search", "kl", "value")}
    model.eval()
    with torch.no_grad():
        for batch in iter_batches(metas, order, adv_scale, batch_size,
                                  buffer_games, None, device):
            out = compute_losses(model, ref, batch, cfg, mask_a, mask_b)
            for key in sums:
                sums[key] += float(out[key].detach()) * out["n"]
            for key in ("n", "top1", "top1_n", "changed", "result_pos",
                        "result_neg", "result_zero", "act_bad",
                        "search_rows"):
                acc[key] += out[key]
    n = max(1, acc["n"])
    return {
        "n": acc["n"],
        "total": sums["total"] / n,
        "awr": sums["awr"] / n,
        "search": sums["search"] / n,
        "kl": sums["kl"] / n,
        "value": sums["value"] / n,
        "top1": acc["top1"] / max(1, acc["top1_n"]),
        "changed": acc["changed"] / n,
        "result_pos": acc["result_pos"],
        "result_neg": acc["result_neg"],
        "result_zero": acc["result_zero"],
        "act_bad": acc["act_bad"],
        "search_rows": acc["search_rows"],
    }


def check_state_dict(state: dict, orig: dict) -> None:
    """Fail unless the export has exactly the original keys/shapes/dtypes."""
    if set(orig) != set(state):
        missing = sorted(set(orig) - set(state))
        extra = sorted(set(state) - set(orig))
        raise SystemExit(f"state_dict keys differ: missing={missing[:5]} "
                         f"extra={extra[:5]}")
    for key, tensor in orig.items():
        mine = state[key]
        if tensor.shape != mine.shape or tensor.dtype != mine.dtype:
            raise SystemExit(
                f"{key}: expected {tensor.shape}/{tensor.dtype}, got "
                f"{mine.shape}/{mine.dtype}")


def copy_bundle(src: Path, dst: Path, overwrite: bool) -> None:
    if dst.resolve() == src.resolve():
        raise SystemExit(f"refusing to overwrite the source bundle {src}")
    if dst.exists():
        if not overwrite:
            raise SystemExit(f"{dst} exists; pass --overwrite")
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pyo")
    for name in ("main.py", "deck.csv"):
        shutil.copy2(src / name, dst / name)
    for name in ("ptcg", "cg", "data"):
        shutil.copytree(src / name, dst / name, ignore=ignore)


def verify_bundle(out_bundle: Path, base: Path, cpu_python: str,
                  heads: int, timeout: float, verbose: bool = True) -> None:
    env = {
        **os.environ,
        "PYTHONPATH": str(base),
        "PYTHONUTF8": "1",
        "PYTHONIOENCODING": "utf-8",
        "PTCG_STRICT": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
    for key in ("PTCG_SEARCH_JSON", "PTCG_TEMP", "PTCG_RECORD_DIR",
                "PTCG_STATS_FILE"):
        env.pop(key, None)

    code = (
        "import sys\n"
        f"sys.path.insert(0, {str(out_bundle)!r})\n"
        "from ptcg.rl.search_agent import SearchAgent\n"
        f"sa = SearchAgent({str(out_bundle / 'model.pt')!r}, "
        f"{str(out_bundle / 'deck.csv')!r}, cfg=None, seed=0, device='cpu', "
        f"data_dir={str(out_bundle / 'data')!r}, heads={int(heads)}, "
        "temp=0.0)\n"
        "print('SearchAgent load OK:', "
        "sum(p.numel() for p in sa.policy.parameters()))\n"
    )
    proc = subprocess.run([cpu_python, "-c", code], cwd=ROOT, env=env,
                          check=False, capture_output=True, text=True,
                          timeout=timeout)
    if proc.returncode != 0:
        tail = (proc.stdout + proc.stderr)[-2000:]
        raise SystemExit(f"SearchAgent load check failed:\n{tail}")
    if verbose:
        print(f"cpu check: {(proc.stdout or '').strip()}")

    tmp = Path(tempfile.mkdtemp(prefix="ei_verify_"))
    try:
        out_json = tmp / "arena.json"
        cmd = [
            cpu_python, str(ROOT / "tools" / "arena.py"),
            "--bot0", str(out_bundle),
            "--bot1", str(ROOT / "bots" / "kassadin"),
            "--games", "2",
            "--quiet",
            "--out", str(out_json),
        ]
        proc = subprocess.run(cmd, cwd=ROOT, env=env, check=False,
                              capture_output=True, text=True, timeout=timeout)
        if proc.returncode != 0 or not out_json.exists():
            tail = (proc.stdout + proc.stderr)[-2000:]
            raise SystemExit(f"arena verification failed (rc="
                             f"{proc.returncode}):\n{tail}")
        data = json.loads(out_json.read_text(encoding="utf-8"))
        if int(data.get("errors", 1)) != 0:
            raise SystemExit(f"arena verification errors: {data.get('errors')}"
                             f"\n{json.dumps(data.get('results'))[:1200]}")
        if verbose:
            print(f"arena check: 2 games, 0 errors, "
                  f"wins={data.get('wins')}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        # loading the bundle in the checks leaves __pycache__ behind;
        # keep the exported bot as clean as the source copy
        for cache in out_bundle.rglob("__pycache__"):
            shutil.rmtree(cache, ignore_errors=True)


def main() -> int:
    args = parse_args()
    if args.epochs <= 0 or args.batch_size <= 0:
        raise SystemExit("--epochs and --batch-size must be positive")
    if not (0.0 <= args.val_frac < 1.0):
        raise SystemExit("--val-frac must be in [0, 1)")
    if args.beta <= 0 or args.w_max <= 0:
        raise SystemExit("--beta and --w-max must be positive")
    if args.search_soft and args.tau <= 0:
        raise SystemExit("--tau must be positive with --search-soft")
    if min(args.lambda_s, args.kl_coef, args.value_coef) < 0:
        raise SystemExit("loss weights must be non-negative")
    if not (0.0 <= args.gae_lambda <= 1.0):
        raise SystemExit("--gae-lambda must be in [0, 1]")
    if args.max_games < 0:
        raise SystemExit("--max-games must be >= 0")
    if args.buffer_games <= 0:
        raise SystemExit("--buffer-games must be positive")
    if args.log_every < 0:
        raise SystemExit("--log-every must be >= 0")
    opp_weights = parse_opp_weights(args.opp_weight)
    if not args.model.is_file():
        raise SystemExit(f"--model {args.model}: not found")
    base = args.base.resolve()
    if not (base / "ptcg" / "rl" / "model.py").exists():
        raise SystemExit(f"{base}: missing ptcg/rl/model.py")

    sys.path.insert(0, str(base))
    import torch
    from ptcg.rl.buffers import MAX_OPTIONS, OFFSETS
    from ptcg.rl.model import PTCGTransformer, arch_from_state_dict

    if args.heads != 8:
        print(f"warning: --heads {args.heads}: the exported main.py still "
              "says HEADS=8; stamp the bundle before shipping it")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    print(f"torch {torch.__version__}  device {device}  base {base}")

    # ---- data index ----------------------------------------------------
    paths = find_npz(args.data)
    found = len(paths)
    if not paths:
        raise SystemExit("no .npz files found under --data")
    if args.max_games > 0 and len(paths) > args.max_games:
        random.Random(args.seed).shuffle(paths)
        paths = paths[:args.max_games]
        print(f"--max-games: using {len(paths)} of {found} files")

    metas: list[dict] = []
    skipped = 0
    for i, path in enumerate(paths, 1):
        try:
            meta = read_meta(path)
        except (OSError, ValueError, KeyError, EOFError,
                zipfile.BadZipFile) as exc:
            print(f"warning: skipped {path}: {exc}")
            skipped += 1
            continue
        if meta["n_rows"] == 0:
            skipped += 1
            continue
        meta["adv"] = compute_advantages(meta.pop("value"), meta["result"],
                                         args.adv, args.gae_lambda)
        meta["opp_w"] = opp_weights.get(meta["opp"].strip().casefold(), 1.0)
        metas.append(meta)
        if i % 500 == 0:
            print(f"indexed {i:,}/{len(paths):,} files ({len(metas):,} usable)")
    if skipped:
        print(f"skipped {skipped} unreadable/empty file(s)")
    if not metas:
        raise SystemExit("all game files were unreadable/empty")

    total_rows = sum(m["n_rows"] for m in metas)
    searched = sum(m["searched"] for m in metas)
    by_result = Counter()
    for m in metas:
        by_result[m["result"]] += m["n_rows"]
    print(f"data: {len(metas)} games, {total_rows:,} rows "
          f"({searched:,} searched), results: "
          f"+1 {by_result[1]:,} / -1 {by_result[-1]:,} / "
          f"0 {by_result[0]:,}")
    if by_result[1] + by_result[-1] == 0:
        print("warning: every row has result=0 (unpatched); AWR and value "
              "losses will be inactive")

    # ---- split by game file ------------------------------------------
    order = list(range(len(metas)))
    random.Random(args.seed).shuffle(order)
    if args.val_frac > 0 and len(order) >= 2:
        n_val = max(1, round(len(order) * args.val_frac))
        n_val = min(n_val, len(order) - 1)
        val_ids = order[:n_val]
        train_ids = order[n_val:]
    elif args.val_frac > 0:
        print("warning: only one game file; validation uses the train file")
        val_ids, train_ids = order[:], order[:]
    else:
        val_ids, train_ids = [], order[:]
    train_rows = sum(metas[i]["n_rows"] for i in train_ids)
    val_rows = sum(metas[i]["n_rows"] for i in val_ids)
    print(f"split: {len(train_ids)} train games ({train_rows:,} rows) "
          f"/ {len(val_ids)} val games ({val_rows:,} rows)")

    # ---- advantage stats (once, over the train split) -----------------
    adv_parts = [metas[i]["adv"] for i in train_ids
                 if metas[i]["result"] != 0]
    flat = (np.concatenate(adv_parts) if adv_parts
            else np.zeros(0, dtype=np.float32)).astype(np.float64,
                                                       copy=False)
    raw_mean = float(flat.mean()) if flat.size else 0.0
    raw_std = float(flat.std()) if flat.size else 0.0
    adv_scale = 1.0
    if args.adv_norm:
        if raw_std > 1e-6:
            adv_scale = 1.0 / raw_std
        elif flat.size:
            print("warning: train advantage std ~0; --adv-norm has no effect")
    used = flat * adv_scale
    if args.adv == "gae":
        label = f"gae (lambda {args.gae_lambda:.2f}, gamma 1.00)"
    else:
        label = "mc (R - v, gamma 1.00)"
    print(f"adv: {label}; train AWR rows {flat.size:,}; "
          f"raw mean {raw_mean:+.4f} std {raw_std:.4f}; "
          f"scale {adv_scale:.4f} "
          f"({'--adv-norm' if args.adv_norm else 'no norm'})")
    if used.size:
        q = np.percentile(used, [1, 5, 25, 50, 75, 95, 99])
        print(f"  used A  mean {used.mean():+.4f}  std {used.std():.4f}  "
              f"p1 {q[0]:+.3f}  p5 {q[1]:+.3f}  p25 {q[2]:+.3f}  "
              f"p50 {q[3]:+.3f}  p75 {q[4]:+.3f}  p95 {q[5]:+.3f}  "
              f"p99 {q[6]:+.3f}")
    else:
        print("  used A  no rows with result != 0 in the train split")

    # Effective AWR weights (clamped before the opponent multiplier).
    log_w_max = math.log(args.w_max)
    w_parts = []
    capped = 0
    for i in train_ids:
        meta = metas[i]
        if meta["result"] == 0:
            continue
        a = meta["adv"].astype(np.float64) * adv_scale
        x = a / args.beta
        capped += int((x >= log_w_max).sum())
        w_parts.append(np.exp(np.minimum(x, log_w_max)) * meta["opp_w"])
    w_all = (np.concatenate(w_parts) if w_parts
             else np.zeros(0, dtype=np.float64))
    if w_all.size:
        q = np.percentile(w_all, [5, 50, 95])
        print(f"awr w: beta {args.beta:.3f}  w_max {args.w_max:.3f}  "
              f"mean {w_all.mean():.3f}  std {w_all.std():.3f}  "
              f"min {w_all.min():.3f}  p5 {q[0]:.3f}  p50 {q[1]:.3f}  "
              f"p95 {q[2]:.3f}  max {w_all.max():.3f}  "
              f"capped {100.0 * capped / max(1, w_all.size):.2f}%")
    if opp_weights:
        per_deck = Counter()
        for i in train_ids:
            meta = metas[i]
            key = meta["opp"].strip().casefold()
            if key in opp_weights:
                per_deck[key] += meta["n_rows"]
        for key, value in sorted(opp_weights.items()):
            matched = per_deck.get(key, 0)
            print(f"  opp-weight {key!r} x{value:g}: {matched:,} train rows")
            if matched == 0:
                print(f"warning: --opp-weight {key!r} matched no train games")
    else:
        print("  opp-weight: all 1.0 (none given)")

    est = (total_rows / len(metas) * min(args.buffer_games, len(metas)))
    print(f"streaming: buffer {args.buffer_games} games "
          f"(~{est * ei.OBS_SIZE * 2 / 1e6:.0f} MB fp16), "
          f"batch {args.batch_size}, eval batch {args.eval_batch_size}")

    # ---- models --------------------------------------------------------
    orig_sd = torch.load(args.model, map_location="cpu")
    orig_sd = {k.replace("module.", ""): v for k, v in orig_sd.items()}
    arch = arch_from_state_dict(orig_sd, heads=args.heads)
    model = PTCGTransformer(**arch)
    model.load_state_dict(orig_sd)
    model.to(device)
    model.freeze_tables()
    for name, param in model.named_parameters():
        if name.startswith(FROZEN_TABLE_PREFIXES):
            param.requires_grad_(False)

    ref = PTCGTransformer(**arch)
    ref.load_state_dict(orig_sd)
    ref.to(device)
    ref.freeze_tables()
    ref.eval()
    for param in ref.parameters():
        param.requires_grad_(False)

    trainable = [p for p in model.parameters() if p.requires_grad]
    n_params = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in trainable)
    print(f"model: {n_params:,} params, {n_train:,} trainable "
          f"(card tables frozen)")

    mask_a, mask_b = OFFSETS["opt_mask"]
    cfg = {
        "beta": args.beta, "w_max": args.w_max,
        "lambda_s": args.lambda_s, "search_soft": args.search_soft,
        "tau": args.tau, "kl_coef": args.kl_coef,
        "value_coef": args.value_coef, "max_options": MAX_OPTIONS,
    }
    opt = torch.optim.AdamW(trainable, lr=args.lr,
                            weight_decay=args.weight_decay)
    rng = random.Random(args.seed + 1)
    best_val = float("inf")
    best_epoch = 0
    best_state = None
    last_train = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_order = train_ids[:]
        rng.shuffle(epoch_order)
        t0 = time.time()
        acc = Counter()
        sums = {k: 0.0 for k in ("total", "awr", "search", "kl", "value")}
        rows_seen = 0
        for batch_no, batch in enumerate(
                iter_batches(metas, epoch_order, adv_scale, args.batch_size,
                             args.buffer_games, rng, device), 1):
            out = compute_losses(model, ref, batch, cfg, mask_a, mask_b)
            opt.zero_grad(set_to_none=True)
            out["total"].backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(trainable, args.grad_clip)
            opt.step()
            for key in sums:
                sums[key] += float(out[key].detach()) * out["n"]
            for key in ("n", "top1", "top1_n", "changed", "result_pos",
                        "result_neg", "result_zero", "act_bad",
                        "search_rows"):
                acc[key] += out[key]
            rows_seen += out["n"]
            if args.log_every and batch_no % args.log_every == 0:
                elapsed = max(1e-9, time.time() - t0)
                pct = 100.0 * rows_seen / max(1, train_rows)
                print(f"  batch {batch_no:,}  "
                      f"{rows_seen:,}/{train_rows:,} rows ({pct:.0f}%)  "
                      f"{rows_seen / elapsed:,.0f} rows/s")
        dt = max(1e-9, time.time() - t0)
        n = max(1, acc["n"])
        train = {k: sums[k] / n for k in sums}
        train.update(n=acc["n"], top1=acc["top1"] / max(1, acc["top1_n"]),
                     changed=acc["changed"] / n,
                     result_pos=acc["result_pos"],
                     result_neg=acc["result_neg"],
                     result_zero=acc["result_zero"],
                     act_bad=acc["act_bad"],
                     search_rows=acc["search_rows"])
        last_train = train

        if val_ids:
            val = evaluate(model, ref, metas, val_ids, adv_scale, cfg,
                           mask_a, mask_b, device, args.eval_batch_size,
                           args.buffer_games)
            score = val["total"]
        else:
            val = None
            score = train["total"]

        print(f"epoch {epoch}/{args.epochs}  "
              f"train {train['n']:,} rows in {dt:.1f}s "
              f"({train['n'] / dt:,.0f} rows/s)")
        print(f"  train  total {train['total']:.4f}  awr {train['awr']:.4f}"
              f"  search {train['search']:.4f}  kl {train['kl']:.4f}"
              f"  value {train['value']:.4f}")
        print(f"  train  top1 {train['top1']:.3f}  "
              f"searched {train['search_rows']:,}  "
              f"result +{train['result_pos']} -{train['result_neg']} "
              f"0/{train['result_zero']}  "
              f"bad_actions {train['act_bad']}")
        if val is not None:
            print(f"  val    total {val['total']:.4f}  awr {val['awr']:.4f}"
                  f"  search {val['search']:.4f}  kl {val['kl']:.4f}"
                  f"  value {val['value']:.4f}")
            print(f"  val    top1 {val['top1']:.3f}  "
                  f"kl(old||new) {val['kl']:.4f}  "
                  f"argmax_changed {val['changed']:.3f}  "
                  f"n {val['n']:,}")
        else:
            print("  val    no held-out games (selecting on train loss)")

        if args.save_every_epoch is not None:
            snap = {k: v.detach().cpu().clone()
                    for k, v in model.state_dict().items()}
            check_state_dict(snap, orig_sd)
            snap_dir = args.save_every_epoch.resolve()
            snap_dir.mkdir(parents=True, exist_ok=True)
            snap_path = snap_dir / f"epoch_{epoch:02d}.pt"
            torch.save(snap, snap_path)
            print(f"  saved {snap_path}")
            del snap

        if score < best_val:
            best_val = score
            best_epoch = epoch
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }

    if best_state is None:
        raise SystemExit("training produced no checkpoint")

    # ---- export --------------------------------------------------------
    check_state_dict(best_state, orig_sd)
    out_bundle = args.out_bundle.resolve()
    out_bundle.parent.mkdir(parents=True, exist_ok=True)
    copy_bundle(DEFAULT_SRC_BUNDLE.resolve(), out_bundle, args.overwrite)
    torch.save(best_state, out_bundle / "model.pt")
    print(f"wrote {out_bundle / 'model.pt'} "
          f"(best epoch {best_epoch}, val {best_val:.4f})")

    if args.verify:
        verify_bundle(out_bundle, base, args.cpu_python, args.heads,
                      args.verify_timeout)
    else:
        print("verification skipped (--no-verify)")

    if last_train is not None:
        print(f"last epoch train loss {last_train['total']:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
