# Issue #272 follow-up: the swappable-pin state is a startup decision, and the engine blocks its own swap

A bug follow-up, not a backlog item. #272 was closed by #338, which added `mlock2(MLOCK_ONFAULT)`
on the pinned ranges, the `pinned-unlocked` startup warning and the eviction line in the stall dump.
The bar here is the same shape: under the same trigger the swap-induced queue eviction is there
before and gone after; no regression at c16 without pressure; and the state is named at startup and
in the dump instead of only warned about.

**The gap #338 left:** its lock refusal "never fails the allocation or the start", which is right for
an allocation. But the default limits make the lock inert: systemd's `DefaultLimitMEMLOCK` is
8388608 (8 MiB) on both the system and the user manager, and a default docker container reports
8192 KiB for soft *and* hard memlock (both measured on this host, 2026-11-29). A host pool maps tens
of GiB the cards can see, so the engine warns once and then serves with those pages on the LRU.
Measured consequence on this rig: a TP2 serve ran 58 minutes, then exited 70 after the 60 s
no-progress verdict with card 0 in `mla_sink_rows` and card 1 in
`ar_ihc_junction_2rank_kernel<4,true,true,false,false>`, `VmSwap` 653 MiB -> 1.23 GiB -> 2.97 GiB
across three dumps and `evicted_ms` +19556 ms in one interval. `cwsr_enable` was 1, so this was not
the CWSR path. Full journal: `crash-20261129-journal.txt` in the serving kit (not committed).

## Commits, machine

- **Merge base / before** = `9b57d74d` (`[measured] M-19: part (a) ... (#345)`), the head of
  `claude/peaceful-wright-hhqnhi` when this PR was rebased. **After** = `95eb3f2d` (code),
  `9ebadf1e` (docs), `f9b83e51` (one gate wording, logged once), plus this record.
  - The branch was first measured on `f1e4311d`, the previous upstream head. Upstream moved during
    the measurement; the branch was rebased and **every arm below was re-run on the new base**, so
    the before arm is the PR's actual merge base. The `f1e4311d` rows are kept in their own section
    because that is where the failure first reproduced under natural pressure, and they are labelled
    with their base.
  - A clean worktree at `9b57d74d` (`wt-base357`) was built for the before arm; the after arm is the
    rebased branch. Both built with
    `-G Ninja -DCMAKE_BUILD_TYPE=Release -DRAD_GPU_TARGETS=gfx1201 -DRAD_BUILD_TESTS=ON`, 0 errors.
- **The two arms differ only in this branch.** Same config, same cards, same load, same trigger.
  Neither arm had a systemd swap block: the unit was started with `MemorySwapMax=infinity` (the
  default), so `memory.swap.max` read `max` at exec. In the after arm the engine wrote `0` to its own
  cgroup file itself; the unit property stayed `infinity` throughout.
- **Machine:**
  - 2 × AMD Radeon AI PRO R9700 (gfx1201), TP2, power cap 210 W each;
  - Linux 7.0.0-44-generic, in-tree amdgpu, `cwsr_enable` 1, HIP via llvm-21 clang++, `hipcc`;
  - 121 GiB RAM, 2 swap files (24 GiB + 32 GiB = 56 GiB), `vm.swappiness` 60;
  - `RLIMIT_MEMLOCK` 8 MiB soft and hard in both arms. The user manager itself has an 8 MiB hard
    limit and no `CAP_SYS_RESOURCE`, so `-p LimitMEMLOCK=infinity` on a user unit is clamped back to
    8 MiB — measured, and the reason the guard exists.
- **Config:** `hy4-u3-tp2-262k-cast.yaml`, model `qwen3.8-27b:auto` (CAST), `tp: 2`,
  `max-model-len: 262144`, `host-pool-mib: 39000`, `prefix-cache-mib: 16384`,
  `checkpoint-slots: 128`, `ngram-placement: disk`.
  - Startup report both arms: `pinned by this process 70.04 GiB (70.03 GiB not locked against swap)`,
    `VmLck` 8144–8152 kB, `VmPin` 0 kB.

## 1. The bar on the merge base: deterministic reclaim, same trigger both arms

Natural reclaim would not pick the engine's card-mapped pages on this base within the harness's
window (section 3), so the trigger was made deterministic: **proactive reclaim on the engine's own
cgroup**, `echo 3G > <engine cgroup>/memory.reclaim`. That is the same kernel path the crash took —
reclaim -> swap-out of card-mapped anon -> MMU notifier -> KFD evicts every queue of the process —
without depending on the LRU happening to choose those pages. Nothing touches a parent cgroup or
another unit. Harness: `reclaim-ab-357.py`; raw: `reclaim-before357-357.json`,
`reclaim-after357-357.json`. Both arms: boot, warm-up, 4 concurrent requests (~1.6k prompt, 512
tokens, temperature 0), the reclaim write, samples at t+0/5/15 s, then 4 more requests.

| | before `9b57d74d` | after (this branch) |
|---|---|---|
| `memory.swap.max` at start | `max` | `0` (written by the engine) |
| reclaim write | **rc 0, 3.03 s** | **rc 1, 0.02 s, `echo: I/O error`** |
| `VmSwap` before -> after | 0 kB -> **1329204 kB** | 0 kB -> **0 kB** |
| `evicted_ms` before -> after | 190 -> **19868** (+19678 ms) | 194 -> **194** (+0 ms) |
| per-queue eviction counters | 66/62/62 -> 6627/6619/6622 | 67/64/63 -> 67/64/63 |
| stall dumps | 0 | 0 |
| unit after | active, status 0 | active, status 0 |
| 4 requests before (s / tok/s) | 13.42 / 13.46 / 12.96 / 13.62 — 38.2 / 38.1 / 39.5 / 37.6 | 13.92 / 13.85 / 13.29 / 13.81 — 36.8 / 37.0 / 38.5 / 37.1 |
| 4 requests after (s / tok/s) | 12.27 / 12.97 / 12.65 / 12.45 — 41.7 / 39.5 / 40.5 / 41.1 | 13.97 / 13.12 / 13.41 / 13.11 — 36.7 / 39.0 / 38.2 / 39.0 |

**Read this honestly.** The trigger reproduces the *mechanism* on the merge base: 1.27 GiB of
card-mapped host memory went to swap and every queue accumulated ~6.6 s of eviction, 19.7 s in total.
With the patch the kernel refuses the reclaim outright (`EIO`, nothing reclaimable because anon
cannot swap), `VmSwap` stays 0 and eviction does not move at all.

It did **not** reproduce a throughput collapse or a stuck-exit in this arm: the queues were evicted
and re-added (CWSR is on) between requests, so the 4 post-reclaim requests ran at normal speed. The
collapse and the exit 70 are what a *sustained* eviction storm does, and those were observed under
natural pressure on `f1e4311d` (section 2) and in the real 58-minute serve. The claim here is
narrow and measured: **the swap path that fires the notifier is open before and closed after.**

The guard's own line, verbatim from the after arm:

```
I device: 70.03 GiB of card-mapped host memory is not locked against swap; wrote 0 to
  /sys/fs/cgroup/user.slice/user-1000.slice/user@1000.service/app.slice/hy4-master.service/memory.swap.max
  (was 'max'), so this process cannot swap and the cards' MMU notifier cannot be fired by reclaim
I pin swap gate: allowed, this process cannot be swapped out; RLIMIT_MEMLOCK is 8.00 MiB:
  70.03 GiB of the 70.04 GiB of host memory the cards map is not locked against swap.
```

The gate line appears exactly once per process.

## 2. Natural pressure on `f1e4311d` — where it first reproduced

Same harness (`pin-swap-verify-20261129.py`), 4 concurrent requests, ~1.6k prompt, 512 tokens,
3 rounds of 75 s, and a separate process faulting 26 GiB with `mmap` + `memset` and holding it
(its RSS sampled at 26.01–26.02 GiB; `MemAvailable` 9.1–11.1 GiB). Before = `f1e4311d` built in
`wt-cast`; after = `7b61bdd0`, the same code before the rebase. Neither arm had a systemd swap block.

| arm | round | evicted_ms start→end | VmSwap last | per-request s | per-request tok/s | stall dumps |
|---|---|---|---|---|---|---|
| before `f1e4311d` | 1 | 2703 → 4430 | 1179784 kB | 11.96 / 11.86 / 12.19 / 11.57 | 42.8 / 43.2 / 42.0 / 44.2 | |
| before | 2 | 6858 → 151757 | 1170548 kB | 55.99 / 56.45 / 56.64 / 56.21 | 9.1 / 9.1 / 9.0 / 9.1 | 2 (09:16:04) |
| before | 3 | 156574 → 156574 | 1166700 kB | 9.17 / 9.30 / 8.98 / 9.49 | 55.8 / 55.1 / 57.0 / 54.0 | |
| after `7b61bdd0` | 1 | 902 → 991 | 0 kB | 11.83 / 11.47 / 11.55 / 11.68 | 43.3 / 44.7 / 44.3 / 43.8 | 0 |
| after | 2 | 991 → 991 | 0 kB | 9.87 / 9.69 / 9.97 / 10.13 | 51.9 / 52.9 / 51.4 / 50.6 | 0 |
| after | 3 | 1027 → 1027 | 0 kB | 9.62 / 9.74 / 8.97 / 9.62 | 53.2 / 52.5 / 57.1 / 53.2 | 0 |

- Eviction growth across the 3 rounds: **before +153871 ms, after +125 ms.**
- Worst round throughput: **before 9.1 tok/s, after 50.6 tok/s** (5.6×). All 12 requests completed in
  both arms; the before arm's round 2 is a stall, not a failure.
- Raw: `pin-swap-BEFORE-20261129.json`, `pin-swap-AFTER-20261129.json`. A re-verification on
  `fbf5aeb0` (wording only) gave VmSwap 0, `evicted_ms` flat at 521, 0 stall dumps, 4 requests
  12.61–13.43 s at 38.1–40.6 tok/s (`pin-swap-AFTER2-20261129.json`).

## 3. Natural pressure on the merge base `9b57d74d` — did NOT reproduce

Reported because it is a negative result and it changes what section 1 is for. Same hog (26 GiB,
RSS verified 26.02 GiB), same request shape, `MemAvailable` 9.8–10.6 GiB. Two protocols, both arms
identical within each:

| protocol | arm | rounds | VmSwap | evicted_ms | worst tok/s | stall dumps |
|---|---|---|---|---|---|---|
| c16 first, then pressure | before `9b57d74d` | 3 | 0 kB throughout | 569 flat | 40.7 | 0 |
| c16 first, then pressure | after (rebased) | 3 | 0 kB throughout | 190 → 315 | 40.1 | 0 |
| warm-up, pressure first | before `9b57d74d` | 3 | 0 kB throughout | 647 flat | 41.2 | 0 |
| warm-up, pressure first | before, extended | 3 more | 0 kB throughout | 647 flat | 43.1 | 0 |
| warm-up, pressure first | after (rebased) | 3 | 0 kB throughout | 189 → 290 | 40.1 | 0 |

So on the new base, ~7.5 minutes of host pressure with only ~10 GiB available never moved a single
page of the engine's 70 GiB to swap. Two candidate reasons, neither proved here:

- **Protocol order matters.** The first attempt ran c16 immediately before the hog, so the 16-way
  load had just touched the whole pool and reclaim had nothing cold to take. Re-running with
  pressure first removed that explanation and it still did not reproduce.
- **Upstream may have changed the page age.** `9b57d74d` is M-19's "stager ring kept warm behind a
  staged step"; a ring that is periodically touched keeps those folios on the active list. This is a
  hypothesis, not a measurement, and it is not claimed as a fix — the pages are still unlocked and
  still swappable, which section 1 demonstrates directly.

Raw: `pin-swap-before357-357.json`, `pin-swap-after357-357.json`, `pin-swap-before357b-357.json`,
`pin-swap-before357c-357.json`, `pin-swap-after357b-357.json`.

## c16 without pressure (no regression)

16 concurrent requests, same prompt and budget, 3 rounds, no hog, on the merge base and the rebased
branch. Aggregate completion tok/s:

| protocol | arm | round 1 | round 2 | round 3 |
|---|---|---|---|---|
| c16 first | before `9b57d74d` | 153.7 | 209.7 | 222.4 |
| c16 first | after (rebased) | 158.9 | 228.4 | 220.4 |
| pressure first | before `9b57d74d` | 157.6 | 227.5 | 221.2 |
| pressure first | after (rebased) | 155.4 | 225.9 | 220.0 |

16/16 completed in every round of both arms in both protocols. **No perf claim is made:** the diff
adds no request-path work — it is a startup decision, one cgroup write, and a conditional line in a
dump that only prints when a queue has already stopped. The rows show the absence of a regression.
For contrast, the earlier `f1e4311d` c16 pair read 110.6 / 152.2 / 143.7 before and 186.7 / 264.1 /
266.1 after; that 1.8× gap was host history, not the change, and the near-identical rows above on the
new base are the reason it is not claimed. Raw: `c16-before-base357-20261129.json`,
`c16-after-rebased357-20261129.json`, `c16-before-base357b-20261129.json`,
`c16-after-rebased357b-20261129.json`, `c16-before-wt-cast-20261129.json`,
`c16-after-wt-memlock-20261129.json`.

## Tests

- Both trees built clean: 1299 targets (`wt-base357`) and 1302 (`wt-memlock`), 0 errors.
- `pin_gate_test`: **80 checks over 8 cases, 0 failures** (62/7 before the wording and once-only
  logging case were added). `kfd_evict_test`: **58 checks over 7 cases, 0 failures.**
- `ctest --test-dir build -LE 'gpu|oot' -j8` on the `f1e4311d`-based trees: 238 tests, 8 failed.
  Re-running those 8 serially in both trees gave the same 7 failures on the unmodified merge base as
  on the branch (`engine_e2e_test` timeout, `table_fill_test`, `chain_scalar_audit`,
  `r4d_emu_attn_shard0/1/2`, `r4d_emu_attn_sweep` segfault); `avx_check` passes serially in both and
  only timed out under `-j8` alongside a live serve. So those failures are this host's, not this
  change's. The same 8 were re-run serially on the **new** base after the rebase: `wt-base357`
  (`9b57d74d`, unmodified) and the rebased branch fail the identical 7 (`engine_e2e_test` timeout,
  `table_fill_test`, `chain_scalar_audit`, `r4d_emu_attn_shard0/1/2`, `r4d_emu_attn_sweep` segfault),
  and `avx_check` passes serially in both. Raw: `serial-8-newbase.log` in the serving kit.
- The refusal arm is exercised card-less by the gate decision table. Its container precondition is
  measured: a default container mounts `/sys/fs/cgroup` `ro` (the write fails with `Read-only file
  system`) and keeps an 8 MiB hard memlock, so the guard no-ops there and the gate would refuse. A
  live refusal was not produced on this host because its own cgroup file is writable, which is the
  guard's success case.

## Confounders, and what was thrown away

- **The first pressure attempt on `f1e4311d` was invalid and is not reported as a result.** Its hog
  reached only 3.95 GiB RSS: the harness ran in the agent's background scope, whose `memory.max` is
  4 GiB. The harness now runs under `systemd-run --user` and samples the hog's RSS, so the pressure
  is proved (26.02 GiB) rather than assumed.
- **A long-prompt run crashed with a different fault and is not this issue.** With ≈9k-token prompts
  the engine died on `HSA_STATUS_ERROR_MEMORY_FAULT`, device 0, kernel `r4dchain_copy`,
  `page-not-present write-to-read-only`, one operand in pageable memory and a pointer 172.10 MiB past
  the end of a range. That matches open issue **#337** (TP2 Hy4, device 0 faults in an `r4dchain`
  kernel on long prompts). Every run above uses short prompts so the two are not confounded.
- **Eviction still grew slightly in some after arms** (+125 ms on `f1e4311d`, +100 ms on the new
  base) with `VmSwap` 0: page migration and compaction can still move card-mapped pages, as #338's
  own measurement notes. The guard removes the swap path, which is the one that produced the
  58-minute-then-dead serve; it does not claim to make the pages unmovable. Only a real mlock does
  that, and that needs the limit raised.
- **The gate decides once, at startup.** Memory pinned after the gate is not re-checked. The guard
  covers the whole process regardless of when a page is pinned, so the protection holds; only the
  gate's *decision* could be stale in the case where the guard failed and the override was set.

## Measured by

Hermes agent for krisf, on the rig above, 2026-11-29. The code was written by DSH runs on the Alibaba
token plan (DeepSeek-V4.1-Flash-1017) from written briefs, including the rebase conflict resolution;
the parent reviewed the diff and the gate placement, built both trees, ran the tests and every GPU
arm, and wrote this record.
