[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bangpateng/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/bangpateng/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

A forecaster that reads one snapshot of Roblox game records and writes a
ranked shortlist (at most 10) of the games under 25,000 total visits most
likely to pass 100,000 visits within the 30 days after the snapshot.

## How it works

`main.ts` (Node 22, stdlib only, deterministic) scores every eligible game
with a logistic model over 22 per-game features — growth shape (log-linear
slopes, recent acceleration, residual scatter), level vs need (last-3 and
last-7 mean daily visits against the daily average still needed, two damped
30-day projections), quality/context (favorites share, session length,
active days, totals, visit concentration), and a launch-shape pair for games
with five or fewer active days. The weights were fitted by plain gradient
descent (L2 = 1) on the 12 public practice snapshots, with leave-one-week-out
cross-validation for every design decision.

The pick threshold is per week kind, read off the established games'
median daily growth factor: quiet weeks 0.25 (at most 5 picks), normal
weeks 0.25 (at most 10), viral weeks 0.20 (at most 10). A dead-week gate
outputs an empty list when all three platform signals sit below their
cutoffs at once — the only answer that scores on a week where nothing
broke out.

## Practice scores (kit checker, bar 0.4)

| Case | Kind | Score |
|------|------|-------|
| ex1 | brief example | 1.0000 |
| p01 | quiet | 0.0000 |
| p02 | quiet | 0.6131 |
| p03 | quiet | 0.7654 |
| p04 | normal | 0.3836 |
| p05 | normal | 0.5087 |
| p06 | normal | 0.6019 |
| p07 | viral | 0.6313 |
| p08 | viral | 0.9364 |
| p09 | viral | 0.7386 |
| p10 | no-breakout | 1.0000 |
| p11 | no-breakout | 1.0000 |
| p12 | no-breakout | 1.0000 |

11 of 13 pass the 0.4 bar; total 8.18 / 13. Runtime ~160–350 ms per case
(cap 2 s); outputs are byte-identical across repeated runs.

## Run

```sh
MAKEFUN_INPUT_DIR=/path/to/in MAKEFUN_OUTPUT_DIR=/path/to/out node main.ts
```

Reads the single `*.in` snapshot from the input dir and writes
`{"ranked": [...]}` to the output dir with the same stem and a `.out`
extension.
