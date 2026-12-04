// Undervisited Radar — Roblox breakout forecaster (make.fun).
// Reads one snapshot JSON from $MAKEFUN_INPUT_DIR (default /input) and writes
// {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (default /output, same stem, .out).
// Node 22, stdlib only. Deterministic, no randomness.
//
// Method (derived in this session from the 12 public practice snapshots):
// a logistic model over 22 per-game features, fitted offline by plain
// gradient descent (L2 = 1) on the 12 practice weeks (2,392 eligible games,
// 68 breakouts), with leave-one-week-out cross-validation for every design
// decision and the final weights refit on all 12 weeks. Leave-one-week-out
// practice total 7.95/13 (10 of 13 cases at the 0.4 bar); final model
// in-sample 8.18/13 (11 of 13; the two misses are a quiet week and a normal
// week that both sit just under the bar).
//
// Features (in order), per game:
//  Growth shape: log-linear slope of log daily visits (zeros excluded), the
//  same slope skipping the launch day, median day-to-day log growth (skipping
//  the launch jump), slope of the last 7 active days, recent acceleration
//  (log of last-3 mean over previous-3 mean), log of last-day over last-3
//  mean, residual scatter around the log-linear fit.
//  Level vs need: last-3 and last-7 mean daily visits, each divided by the
//  daily average still needed to reach 100,000 visits in 30 days; two damped
//  30-day projections (growth excess decaying 0.85 and 0.6 per day).
//  Quality / context: favorites share, average session length, active days
//  (m/14), log total visits, log days since release, coefficient of variation
//  of daily visits, share of total visits earned in the last 14 days,
//  launch-day share of the 14-day total, recent share (last 3 days over the
//  14-day total).
//  Launch shape (only for games with <= 5 active days, else 0): day-to-day
//  coefficient of variation after the launch day, and whether the last day
//  is the max active day.
//
// Picks: games with modelled breakout chance above a threshold, at most 10,
// likeliest first. The threshold is per week kind (kind read off the
// established games' median daily growth factor): quiet weeks 0.25 with at
// most 5 picks, normal weeks 0.25 with at most 10, viral weeks 0.20 with at
// most 10. Cross-validation: 0.20 beats 0.15 overall, 0.25 helps quiet and
// normal weeks but hurts viral ones, hence the split.
//
// Dead-week gate (separate from the model): the program outputs an empty list
// when all three platform signals sit below their cutoffs at once —
// established games' (visits >= 25,000) median daily growth factor < 0.982,
// share of full-history games (released >= 14 days ago) still growing
// (log-slope > 0) < 0.30, and established games' last-week / first-week
// volume < 0.98 — with the three shortfalls summing above 0.05. On the
// practice data this fires exactly on the three no-breakout weeks and on no
// breakout week; the gate is the only thing that saves the no-breakout
// cases, where any pick scores 0 and only an empty list scores 1.

import { readdirSync, readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join, basename } from "node:path";

type Game = {
  id: string;
  visits: number;
  favorites: number;
  avg_session_min: number;
  days_since_release: number;
  daily_visits: number[];
};

// Fitted weights (logistic model, raw feature space), refit on all 12 weeks.
const W: number[] = [
  10.697834, 4.555912, -1.034388, -2.241565, 0.223479, 1.089787, -5.939225,
  -1.270224, -0.390425, 1.555923, 1.175114, 12.290593, 0.031448, 1.898685,
  0.844599, -0.124846, 0.025895, 1.540140, 1.004970, 1.899723, 2.745378,
  -2.058108,
];
const B = -14.522457;

const mean = (a: number[]): number => (a.length ? a.reduce((x, y) => x + y, 0) / a.length : 0);
const sum = (a: number[]): number => a.reduce((x, y) => x + y, 0);
const median = (a: number[]): number => {
  if (!a.length) return 0;
  const s = [...a].sort((x, y) => x - y);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
};
const std = (a: number[]): number => {
  if (a.length < 2) return 0;
  const m = mean(a);
  return Math.sqrt(a.reduce((s, v) => s + (v - m) ** 2, 0) / a.length);
};

// OLS slope (and residual sd) of y on x.
function ols(xs: number[], ys: number[]): { b: number; residSd: number } {
  const n = xs.length;
  if (n < 2) return { b: 0, residSd: 0 };
  const mx = mean(xs), my = mean(ys);
  let sxx = 0, sxy = 0;
  for (let i = 0; i < n; i++) { sxx += (xs[i] - mx) ** 2; sxy += (xs[i] - mx) * (ys[i] - my); }
  const b = sxx === 0 ? 0 : sxy / sxx;
  const a = my - b * mx;
  let ss = 0;
  for (let i = 0; i < n; i++) ss += (ys[i] - (a + b * xs[i])) ** 2;
  return { b, residSd: Math.sqrt(ss / Math.max(1, n - 2)) };
}

// Log-linear slope of a game's daily visits (zeros excluded), as a factor.
function logSlopeFactor(d: number[]): number {
  const act: [number, number][] = [];
  for (let i = 0; i < d.length; i++) if (d[i] > 0) act.push([i, Math.log(d[i])]);
  return Math.exp(ols(act.map(([i]) => i), act.map(([, v]) => v)).b);
}

function features(g: Game): number[] {
  const d = g.daily_visits;
  const n = d.length;
  const act: [number, number][] = [];
  for (let i = 0; i < n; i++) if (d[i] > 0) act.push([i, d[i]]);
  const m = act.length;
  const logs = act.map(([i, v]): [number, number] => [i, Math.log(v)]);
  const xs = logs.map(([i]) => i), ys = logs.map(([, v]) => v);
  const slopeAll = ols(xs, ys);
  const slopeSkip = ols(xs.slice(1), ys.slice(1));
  const ratios: number[] = [];
  for (let k = 1; k < act.length; k++) {
    if (act[k - 1][1] > 0 && act[k][1] > 0) ratios.push(Math.log(act[k][1] / act[k - 1][1]));
  }
  const medGrowth = ratios.length > 1 ? median(ratios.slice(1)) : ratios.length ? ratios[0] : 0;
  const last7 = logs.slice(-7);
  const slopeLast7 = ols(last7.map(([i]) => i), last7.map(([, v]) => v));
  const last3 = d.slice(-3), prev3 = d.slice(-6, -3);
  const accel = mean(prev3) > 0 ? Math.log(mean(last3) / mean(prev3)) : 0;
  const lastDayRatio = mean(last3) > 0 ? Math.log(d[n - 1] / mean(last3)) : 0;
  const resid = slopeAll.residSd;
  const need = Math.max(1, (100000 - g.visits) / 30);
  const last3need = mean(last3) / need;
  const last7need = mean(d.slice(-7)) / need;
  const f = Math.exp(Math.max(-0.3, Math.min(0.3, slopeAll.b)));
  const excess = f - 1;
  const proj = (decay: number): number => {
    const base = mean(last3);
    let tot = 0;
    for (let t = 0; t < 30; t++) tot += Math.max(0, base * (1 + excess * decay ** t));
    return tot / 100000;
  };
  const favShare = g.visits > 0 ? g.favorites / g.visits : 0;
  const activeDays = m / 14;
  const cv = mean(d) > 0 ? std(d) / mean(d) : 0;
  const share14 = g.visits > 0 ? sum(d) / g.visits : 0;
  const launchShare = sum(d) > 0 && act.length ? act[0][1] / sum(d) : 0;
  const recentShare = sum(d) > 0 ? sum(last3) / sum(d) : 0;
  let launchCv = 0, lastIsMax = 0;
  if (m <= 5 && m >= 2) {
    const after = act.slice(1).map(([, v]) => v);
    launchCv = mean(after) > 0 ? std(after) / mean(after) : 0;
    const maxAct = Math.max(...act.map(([, v]) => v));
    lastIsMax = d[n - 1] >= maxAct ? 1 : 0;
  }
  return [
    slopeAll.b, slopeSkip.b, medGrowth, slopeLast7.b, accel, lastDayRatio, resid,
    last3need, last7need, proj(0.85), proj(0.6),
    favShare, g.avg_session_min, activeDays, Math.log(Math.max(1, g.visits)),
    Math.log(Math.max(1, g.days_since_release)), cv, share14, launchShare,
    recentShare, launchCv, lastIsMax,
  ];
}

function breakoutChance(x: number[]): number {
  let z = B;
  for (let j = 0; j < W.length; j++) z += W[j] * x[j];
  return 1 / (1 + Math.exp(-Math.max(-30, Math.min(30, z))));
}

// Platform signals for the dead-week gate and the week-kind classification.
function platformSignals(games: Game[]): { medFactor: number; shareGrowing: number; volRatio: number; gaps: number; dead: boolean } {
  const est = games.filter((g) => g.visits >= 25000);
  const medFactor = est.length >= 10 ? median(est.map((g) => logSlopeFactor(g.daily_visits))) : 1.0;
  const fullHist = games.filter((g) => g.days_since_release >= 14);
  let growing = 0;
  for (const g of fullHist) {
    const d = g.daily_visits;
    const act: [number, number][] = [];
    for (let i = 0; i < d.length; i++) if (d[i] > 0) act.push([i, Math.log(d[i])]);
    if (ols(act.map(([i]) => i), act.map(([, v]) => v)).b > 0) growing++;
  }
  const shareGrowing = fullHist.length >= 10 ? growing / fullHist.length : 1.0;
  const half = 7;
  const firstVol = sum(est.map((g) => sum(g.daily_visits.slice(0, half))));
  const lastVol = sum(est.map((g) => sum(g.daily_visits.slice(-half))));
  const volRatio = firstVol > 0 ? lastVol / firstVol : 1.0;
  const gaps = Math.max(0, 0.982 - medFactor) + Math.max(0, 0.30 - shareGrowing) + Math.max(0, 0.98 - volRatio);
  const dead = medFactor < 0.982 && shareGrowing < 0.30 && volRatio < 0.98 && gaps > 0.05;
  return { medFactor, shareGrowing, volRatio, gaps, dead };
}

function rank(games: Game[]): string[] {
  const sig = platformSignals(games);
  if (sig.dead) return [];
  // Week kind from the established games' median growth factor.
  let thr = 0.25, maxPicks = 10;
  if (sig.medFactor < 0.999) { thr = 0.25; maxPicks = 5; } // quiet
  else if (sig.medFactor > 1.01) { thr = 0.20; maxPicks = 10; } // viral
  // else normal: 0.25, 10
  const scored = games
    .filter((g) => g.visits < 25000)
    .map((g) => ({ id: g.id, p: breakoutChance(features(g)) }))
    .sort((a, b) => b.p - a.p);
  return scored.filter((s) => s.p >= thr).slice(0, maxPicks).map((s) => s.id);
}

function main(): void {
  const inDir = process.env.MAKEFUN_INPUT_DIR || "/input";
  const outDir = process.env.MAKEFUN_OUTPUT_DIR || "/output";
  let ranked: string[] = [];
  try {
    const files = readdirSync(inDir).filter((f) => f.endsWith(".in")).sort();
    if (files.length) {
      const name = files[0];
      // Strip a leading byte-order mark if the snapshot carries one, so the
      // parse below does not throw on an otherwise valid file.
      const raw = readFileSync(join(inDir, name), "utf8").replace(/^﻿/, "");
      const snap = JSON.parse(raw);
      const games: Game[] = Array.isArray(snap.games) ? snap.games : [];
      ranked = rank(games);
      const stem = basename(name, ".in");
      if (!existsSync(outDir)) mkdirSync(outDir, { recursive: true });
      writeFileSync(join(outDir, `${stem}.out`), JSON.stringify({ ranked }) + "\n", "utf8");
      return;
    }
  } catch {
    ranked = [];
  }
  // No readable input: still write an empty answer so the run completes.
  try {
    if (!existsSync(outDir)) mkdirSync(outDir, { recursive: true });
    writeFileSync(join(outDir, "answer.out"), JSON.stringify({ ranked }) + "\n", "utf8");
  } catch {
    // nothing more to do
  }
}

main();
