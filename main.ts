// Tidy Tide — defensive hourly basket for the Solana bars replay.
//
// Idea: the final window is 72 unseen hours ranked against buy-and-hold, so
// the edge is mostly *not being fully invested through a drawdown* while
// still capturing most of an uptrend. Exposure follows the equal-weight
// index trend (24h + 72h), weights tilt gently toward relative strength and
// away from volatility, and rebalancing is rare (every 12 bars, drift band)
// so fees and pool impact stay small. Sells and buys are split across two
// bars because sell proceeds cannot fund buys in the same reply.
// Fully deterministic: no clock, no randomness, no environment reads.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const SYMBOLS = ['FARTCOIN', 'JITOSOL', 'POPCAT', 'RAY', 'SOL', 'WETH', 'WIF'];
const SLIP_BPS = 300;
const MIN_TRADE = 65_000_000n; // 65 USDC in quote units (6 decimals): skip dust rebalances
const CAP = 0.24; // per-symbol weight cap (harness cap is 25%)

const history = new Map<string, number[]>();
for (const s of SYMBOLS) history.set(s, []);
let exposure = 0.85;
let pendingBuys = false;
let started = false;

function clamp(x: number, lo: number, hi: number): number {
  return x < lo ? lo : x > hi ? hi : x;
}

function ret(sym: string, bars: number): number {
  const h = history.get(sym)!;
  if (h.length < 2) return 0;
  const k = Math.min(bars, h.length - 1);
  const past = h[h.length - 1 - k]!;
  return past > 0 ? h[h.length - 1]! / past - 1 : 0;
}

function vol(sym: string, bars: number): number {
  const h = history.get(sym)!;
  const k = Math.min(bars, h.length - 1);
  if (k < 3) return 0.01;
  let mean = 0;
  const rs: number[] = [];
  for (let i = h.length - k; i < h.length; i++) {
    const r = Math.log(h[i]! / h[i - 1]!);
    rs.push(r);
    mean += r;
  }
  mean /= rs.length;
  let v = 0;
  for (const r of rs) v += (r - mean) * (r - mean);
  return Math.sqrt(v / rs.length);
}

function gate(sym: string): number {
  // Per-symbol trend gate: sigmoid of the trailing 14h return.
  return 0.1 + 0.9 / (1 + Math.exp(-ret(sym, 14) / 0.044));
}

function targets(): { exp: number; weights: Map<string, number> } {
  const gates = new Map<string, number>();
  let gateSum = 0;
  for (const s of SYMBOLS) {
    const g = gate(s);
    gates.set(s, g);
    gateSum += g;
  }
  const exp = 0.35 + 0.62 * (gateSum / SYMBOLS.length);
  const raw = new Map<string, number>();
  let total = 0;
  for (const s of SYMBOLS) {
    const r = gates.get(s)! / (1 + 4 * vol(s, 24));
    raw.set(s, r);
    total += r;
  }
  const w = new Map<string, number>();
  for (const s of SYMBOLS) w.set(s, raw.get(s)! / total);
  for (let iter = 0; iter < 8; iter++) {
    let excess = 0;
    let free = 0;
    for (const s of SYMBOLS) {
      if (w.get(s)! > CAP) {
        excess += w.get(s)! - CAP;
        w.set(s, CAP);
      } else free += w.get(s)!;
    }
    if (excess <= 1e-9 || free <= 0) break;
    for (const s of SYMBOLS) if (w.get(s)! < CAP) w.set(s, w.get(s)! + (excess * w.get(s)!) / free);
  }
  let sum = 0;
  for (const s of SYMBOLS) sum += w.get(s)!;
  for (const s of SYMBOLS) w.set(s, w.get(s)! / sum);
  return { exp, weights: w };
}

function heldValue(state: BarsState, sym: string): bigint {
  const p = state.positions.get(sym);
  return p ? state.value(sym, p.qty) : 0n;
}

function rebalance(state: BarsState, phase: 'sell' | 'buy'): OrderInput[] {
  const equity = Number(state.equity);
  const t = targets();
  if (phase === 'sell') exposure = t.exp;
  const exp = exposure;
  const weights = t.weights;
  const orders: OrderInput[] = [];
  for (const s of SYMBOLS) {
    const target = equity * exp * weights.get(s)!;
    const held = Number(heldValue(state, s));
    const diff = target - held;
    if (phase === 'sell' && diff < -Number(MIN_TRADE)) {
      const p = state.positions.get(s)!;
      const frac = Math.min(1, -diff / Math.max(held, 1));
      const qty = (p.qty * BigInt(Math.floor(frac * 1_000_000))) / 1_000_000n;
      if (qty > 0n) orders.push({ side: 'sell', symbol: s, qty, max_slippage_bps: SLIP_BPS });
    }
    if (phase === 'buy' && diff > Number(MIN_TRADE)) {
      let spend = BigInt(Math.floor(diff));
      const room = state.weightRoom(s);
      if (spend > room) spend = room;
      if (spend > state.cash) spend = state.cash;
      if (spend >= MIN_TRADE) {
        orders.push({ side: 'buy', symbol: s, notional_quote_units: spend, max_slippage_bps: SLIP_BPS });
      }
    }
  }
  return orders.slice(0, 16);
}

await runBars({
  onBatch(state: BarsState, batch: { bars: { symbol: string; c: string }[] }) {
    for (const b of batch.bars) {
      const h = history.get(b.symbol);
      if (h) h.push(Number(BigInt(b.c)));
    }
    if (state.warmingUp) return [];
    const seq = state.seq - state.warmupBars;
    if (!started) {
      started = true;
      // Cold start: deploy immediately, equal weight at base exposure.
      const orders: OrderInput[] = [];
      const per = (state.cash * 85n) / 100n / BigInt(SYMBOLS.length);
      for (const s of SYMBOLS) {
        if (state.close(s) !== null) {
          orders.push({ side: 'buy', symbol: s, notional_quote_units: per, max_slippage_bps: SLIP_BPS });
        }
      }
      return orders;
    }
    if (pendingBuys) {
      pendingBuys = false;
      return rebalance(state, 'buy');
    }
    if (seq > 0 && seq % 12 === 0) {
      const t = targets();
      const equity = Number(state.equity);
      let drift = 0;
      for (const s of SYMBOLS) {
        const held = Number(heldValue(state, s)) / equity;
        drift = Math.max(drift, Math.abs(held - exposure * t.weights.get(s)!));
      }
      if (drift > 0.04 || Math.abs(t.exp - exposure) > 0.05) {
        const sells = rebalance(state, 'sell');
        pendingBuys = true;
        return sells;
      }
    }
    return [];
  },
});
