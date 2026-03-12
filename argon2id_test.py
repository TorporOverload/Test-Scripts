"""
argon2id_calibrate.py
Automatically benchmarks Argon2id across memory, t_cost, and parallelism
to find every parameter set that falls within the target time window,
then recommends the most memory-hard option.

Requires: pip install cryptography
"""

import os
import time
from cryptography.hazmat.primitives.kdf.argon2 import Argon2id

# ── Benchmark settings ────────────────────────────────────────────────────────
PASSWORD    = b"benchmark_password_test"
SALT        = b"saltsaltsaltsalt"   # exactly 16 bytes
HASH_LEN    = 32                    # output length in bytes
ROUNDS      = 3                     # averages per measurement

TARGET_LOW  = 0.5                   # seconds — lower bound of acceptable window
TARGET_HIGH = 0.75                  # seconds — upper bound

# memory sweep: start at MEM_START_MIB, double until MEM_CAP_MIB
MEM_START_MIB = 64
MEM_CAP_MIB   = 2048               # 2 GiB hard cap

# t_cost (iterations) ranges for each phase
T_COST_INITIAL    = [1, 2, 3]      # tried in the outer loop
T_COST_FINE_MAX   = 20             # ceiling for Phase-2 fine sweep

CPU_COUNT = os.cpu_count() or 1
# ─────────────────────────────────────────────────────────────────────────────


def bench(memory_kib: int, t_cost: int, parallelism: int) -> float:
    """
    Return the mean wall-clock seconds over ROUNDS invocations.
    memory_kib is in kibibytes — the unit cryptography's Argon2id uses natively.
    """
    times = []
    for _ in range(ROUNDS):
        start = time.perf_counter()
        kdf = Argon2id(
            length=HASH_LEN,
            salt=SALT,
            iterations=t_cost,
            memory_cost=memory_kib,   # KiB
            lanes=parallelism,
        )
        kdf.derive(PASSWORD)
        times.append(time.perf_counter() - start)
    return sum(times) / len(times)


def calibrate_one(parallelism: int, t_cost: int) -> list[dict]:
    """
    For a fixed (parallelism, t_cost), sweep memory and collect every
    configuration that falls inside [TARGET_LOW, TARGET_HIGH].

    If the memory sweep jumps from below to above the window without landing
    inside it, a Phase-2 t_cost fine-sweep is run at the last memory value
    that was still under the target.
    """
    hits: list[dict] = []
    mem_kib   = MEM_START_MIB * 1024
    last_under: int | None = None    # highest mem that was still too fast

    # ── Phase 1: double memory until over the ceiling ─────────────────────────
    while mem_kib <= MEM_CAP_MIB * 1024:
        elapsed = bench(mem_kib, t_cost, parallelism)
        tag = ""

        if TARGET_LOW <= elapsed <= TARGET_HIGH:
            tag = "  ← SWEET SPOT"
            hits.append({
                "memory_kib":  mem_kib,
                "t_cost":      t_cost,
                "parallelism": parallelism,
                "time_s":      elapsed,
            })
        elif elapsed < TARGET_LOW:
            last_under = mem_kib
        else:                        # elapsed > TARGET_HIGH
            tag = "  ← over target"

        print(
            f"    m={mem_kib // 1024:5d} MiB  "
            f"t={t_cost:2d}  p={parallelism}  "
            f"→ {elapsed:.3f}s{tag}"
        )

        if elapsed > TARGET_HIGH:
            break
        mem_kib *= 2

    # ── Phase 2: no hit yet — fix memory, sweep t_cost ───────────────────────
    if not hits and last_under is not None:
        mem_kib = last_under
        print(
            f"\n    [Phase 2] t_cost sweep at m={mem_kib // 1024} MiB, "
            f"p={parallelism}:"
        )
        for t in range(1, T_COST_FINE_MAX + 1):
            elapsed = bench(mem_kib, t, parallelism)
            tag = ""

            if TARGET_LOW <= elapsed <= TARGET_HIGH:
                tag = "  ← SWEET SPOT"
                hits.append({
                    "memory_kib":  mem_kib,
                    "t_cost":      t,
                    "parallelism": parallelism,
                    "time_s":      elapsed,
                })
            elif elapsed > TARGET_HIGH:
                tag = "  ← over target"

            print(
                f"    m={mem_kib // 1024:5d} MiB  "
                f"t={t:2d}  p={parallelism}  "
                f"→ {elapsed:.3f}s{tag}"
            )

            if elapsed > TARGET_HIGH:
                break

    return hits


def parallelism_candidates() -> list[int]:
    """
    Return a deduplicated, sorted list of parallelism values to test.
    Always includes 1; adds powers of two up to CPU_COUNT.
    """
    cands = {1}
    p = 2
    while p <= CPU_COUNT:
        cands.add(p)
        p *= 2
    cands.add(CPU_COUNT)
    return sorted(cands)


def find_optimum() -> None:
    p_list = parallelism_candidates()

    print(f"\n{'═' * 62}")
    print(f"  Argon2id Auto-Calibration")
    print(f"  Target window : {TARGET_LOW}s – {TARGET_HIGH}s per hash")
    print(f"  CPU cores     : {CPU_COUNT}")
    print(f"  Parallelism   : {p_list}")
    print(f"  t_cost tried  : {T_COST_INITIAL} (Phase 2 fine-sweeps if needed)")
    print(f"{'═' * 62}")

    all_hits: list[dict] = []

    for p in p_list:
        for t in T_COST_INITIAL:
            print(f"\n  ▶ p={p}, t={t} — memory sweep:")
            hits = calibrate_one(parallelism=p, t_cost=t)
            all_hits.extend(hits)

    # ── Summary ───────────────────────────────────────────────────────────────
    # Deduplicate: Phase-2 sweeps may re-test configs already hit in Phase-1.
    seen: set[tuple] = set()
    unique_hits: list[dict] = []
    for r in all_hits:
        key = (r["memory_kib"], r["t_cost"], r["parallelism"])
        if key not in seen:
            seen.add(key)
            unique_hits.append(r)
    all_hits = unique_hits

    print(f"\n{'═' * 62}")
    if not all_hits:
        print("  No sweet spot found in any configuration.")
        print("  Try widening TARGET_LOW / TARGET_HIGH or lowering MEM_START_MIB.")
        print(f"{'═' * 62}\n")
        return

    # Sort: highest memory first (most memory-hard = most secure),
    # then highest t_cost, then lowest parallelism.
    all_hits.sort(
        key=lambda r: (-r["memory_kib"], -r["t_cost"], r["parallelism"])
    )

    print("  All configurations inside the target window:\n")
    print(
        f"  {'Memory':>10}  {'t_cost':>6}  {'p':>4}  {'time':>8}"
    )
    print(f"  {'-'*10}  {'-'*6}  {'-'*4}  {'-'*8}")
    for r in all_hits:
        print(
            f"  {r['memory_kib'] // 1024:>7d} MiB  "
            f"{r['t_cost']:>6d}  "
            f"{r['parallelism']:>4d}  "
            f"{r['time_s']:>7.3f}s"
        )

    best = all_hits[0]   # highest memory in target window
    print(f"\n  ★  Recommended (most memory-hard within target):")
    print(f"       memory_cost = {best['memory_kib']} KiB  "
          f"({best['memory_kib'] // 1024} MiB)")
    print(f"       iterations  = {best['t_cost']}")
    print(f"       parallelism = {best['parallelism']}")
    print(f"       hash time  ≈ {best['time_s']:.3f}s")
    print(f"{'═' * 62}\n")


if __name__ == "__main__":
    find_optimum()