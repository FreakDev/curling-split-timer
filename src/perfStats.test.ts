import { describe, expect, it } from 'vitest';
import { CounterRate, FrameDropCounter, PerfRecorder, RateMeter, RollingStats, quantileSorted, summarize } from './perfStats';

describe('perfStats', () => {
  it('summarizes median, p95 and max', () => {
    const values = Array.from({ length: 100 }, (_, i) => i + 1); // 1..100
    const s = summarize(values);
    expect(s.n).toBe(100);
    expect(s.median).toBe(50);
    expect(s.p95).toBe(95);
    expect(s.max).toBe(100);
    expect(s.mean).toBeCloseTo(50.5, 6);
    expect(s.last).toBe(100);
    expect(quantileSorted([7], 0.95)).toBe(7);
    expect(Number.isNaN(summarize([]).median)).toBe(true);
  });

  it('keeps a sliding window but cumulative totals', () => {
    const r = new RollingStats(3);
    [10, 20, 30, 40, NaN].forEach((v) => r.push(v));
    expect(r.values()).toEqual([20, 30, 40]);
    expect(r.summary().max).toBe(40);
    expect(r.total).toBe(4);
    expect(r.sumAll).toBe(100);
    expect(r.maxAll).toBe(40);
    r.reset();
    expect(r.values()).toEqual([]);
    expect(r.total).toBe(0);
  });

  it('measures event and counter rates', () => {
    const m = new RateMeter(2000);
    for (let i = 0; i <= 30; i++) m.tick(i * 33.3333);
    expect(m.rate(1000)).toBeCloseTo(30, 0);

    const c = new CounterRate(2000);
    // 60 images présentées par seconde, observées seulement 20 fois par seconde
    for (let i = 0; i <= 20; i++) c.push(i * 50, i * 3);
    expect(c.rate()).toBeCloseTo(60, 6);
    c.push(1100, 0); // compteur réinitialisé (nouvelle source)
    expect(c.rate()).toBe(0);
  });

  it('counts skipped frames from presented frame counters', () => {
    const d = new FrameDropCounter();
    expect(d.onFrame(10)).toBe(0);
    expect(d.onFrame(11)).toBe(0);
    expect(d.onFrame(14)).toBe(2);
    expect(d.onFrame(undefined)).toBe(0);
    expect(d.processed).toBe(4);
    expect(d.dropped).toBe(2);
    expect(d.dropRatio()).toBeCloseTo(2 / 6, 6);
  });

  it('aggregates per-stage timings', () => {
    const p = new PerfRecorder(50);
    for (let i = 0; i < 10; i++) {
      p.record('grab', 1);
      p.record('total', i);
    }
    const s = p.summaries();
    expect(s.grab.median).toBe(1);
    expect(s.total.max).toBe(9);
    expect(s.hdRead.n).toBe(0);
    expect(p.totals().total.sumMs).toBe(45);
    p.reset();
    expect(p.summaries().total.n).toBe(0);
  });
});
