/**
 * Statistiques de performance (page de debug) : fenêtres glissantes par étape de traitement,
 * cadence effective et images perdues. Aucune dépendance au DOM (testable).
 */

export interface StatSummary {
  n: number;
  last: number;
  mean: number;
  median: number;
  p95: number;
  max: number;
}

/** Quantile (0..1) par rang le plus proche sur un tableau déjà trié. */
export function quantileSorted(sorted: ArrayLike<number>, q: number): number {
  const n = sorted.length;
  if (n === 0) return NaN;
  const idx = Math.min(n - 1, Math.max(0, Math.ceil(q * n) - 1));
  return sorted[idx];
}

export function summarize(values: ArrayLike<number>): StatSummary {
  const n = values.length;
  if (n === 0) return { n: 0, last: NaN, mean: NaN, median: NaN, p95: NaN, max: NaN };
  const sorted = Float64Array.from(values).sort();
  let sum = 0;
  for (let i = 0; i < n; i++) sum += sorted[i];
  return {
    n,
    last: values[n - 1],
    mean: sum / n,
    median: quantileSorted(sorted, 0.5),
    p95: quantileSorted(sorted, 0.95),
    max: sorted[n - 1],
  };
}

/** Fenêtre glissante de mesures (tampon circulaire de taille fixe). */
export class RollingStats {
  private readonly buf: Float64Array;
  private start = 0;
  private size = 0;
  /** Nombre total de mesures depuis la création (ou le dernier reset) */
  total = 0;
  /** Somme et maximum depuis le début (toutes mesures confondues) */
  sumAll = 0;
  maxAll = -Infinity;

  constructor(readonly capacity = 300) {
    this.buf = new Float64Array(Math.max(1, capacity));
  }

  push(v: number): void {
    if (!Number.isFinite(v)) return;
    const cap = this.buf.length;
    if (this.size < cap) {
      this.buf[(this.start + this.size) % cap] = v;
      this.size++;
    } else {
      this.buf[this.start] = v;
      this.start = (this.start + 1) % cap;
    }
    this.total++;
    this.sumAll += v;
    if (v > this.maxAll) this.maxAll = v;
  }

  values(): number[] {
    const out: number[] = [];
    const cap = this.buf.length;
    for (let i = 0; i < this.size; i++) out.push(this.buf[(this.start + i) % cap]);
    return out;
  }

  summary(): StatSummary {
    return summarize(this.values());
  }

  reset(): void {
    this.start = 0;
    this.size = 0;
    this.total = 0;
    this.sumAll = 0;
    this.maxAll = -Infinity;
  }
}

/** Cadence d'événements (par seconde) sur une fenêtre de temps glissante. */
export class RateMeter {
  private times: number[] = [];

  constructor(readonly windowMs = 2000) {}

  tick(nowMs: number): void {
    this.times.push(nowMs);
    this.prune(nowMs);
  }

  rate(nowMs: number): number {
    this.prune(nowMs);
    const n = this.times.length;
    if (n < 2) return 0;
    const span = this.times[n - 1] - this.times[0];
    return span > 0 ? ((n - 1) * 1000) / span : 0;
  }

  reset(): void {
    this.times = [];
  }

  private prune(nowMs: number): void {
    while (this.times.length > 0 && nowMs - this.times[0] > this.windowMs) this.times.shift();
  }
}

/** Cadence d'un compteur croissant (ex. images présentées par la caméra) sur une fenêtre glissante. */
export class CounterRate {
  private samples: Array<{ t: number; c: number }> = [];

  constructor(readonly windowMs = 2000) {}

  push(nowMs: number, counter: number): void {
    if (!Number.isFinite(counter)) return;
    const last = this.samples[this.samples.length - 1];
    if (last && counter < last.c) this.samples = [];
    this.samples.push({ t: nowMs, c: counter });
    while (this.samples.length > 2 && nowMs - this.samples[0].t > this.windowMs) this.samples.shift();
  }

  rate(): number {
    const n = this.samples.length;
    if (n < 2) return 0;
    const a = this.samples[0];
    const b = this.samples[n - 1];
    return b.t > a.t ? ((b.c - a.c) * 1000) / (b.t - a.t) : 0;
  }

  reset(): void {
    this.samples = [];
  }
}

/**
 * Compteur d'images perdues à partir du compteur d'images présentées (`presentedFrames` de
 * requestVideoFrameCallback) : un saut de N signifie N-1 images non traitées.
 */
export class FrameDropCounter {
  private lastPresented: number | null = null;
  processed = 0;
  dropped = 0;

  onFrame(presentedFrames: number | undefined): number {
    this.processed++;
    if (presentedFrames === undefined || !Number.isFinite(presentedFrames)) return 0;
    let gap = 0;
    if (this.lastPresented !== null && presentedFrames > this.lastPresented) {
      gap = presentedFrames - this.lastPresented - 1;
      this.dropped += gap;
    }
    this.lastPresented = presentedFrames;
    return gap;
  }

  /** Part d'images perdues parmi celles présentées */
  dropRatio(): number {
    const seen = this.processed + this.dropped;
    return seen > 0 ? this.dropped / seen : 0;
  }

  reset(): void {
    this.lastPresented = null;
    this.processed = 0;
    this.dropped = 0;
  }
}

/** Étapes mesurées pour chaque image traitée */
export const FRAME_STAGES = ['grab', 'detect', 'hdRead', 'hdCompute', 'state', 'track', 'overlay', 'total'] as const;
export type FrameStage = (typeof FRAME_STAGES)[number];

export const STAGE_LABELS: Record<FrameStage, string> = {
  grab: 'Capture + réduction',
  detect: 'Détection / suivi',
  hdRead: 'Lecture recadrage HD',
  hdCompute: 'Calcul raffinement HD',
  state: 'Automate',
  track: 'Tracker (total)',
  overlay: 'Dessin overlay',
  total: 'Total image',
};

/** Agrège les durées par étape et les cadences. */
export class PerfRecorder {
  readonly stages = new Map<FrameStage, RollingStats>();
  readonly processedRate = new RateMeter();
  readonly presentedRate = new CounterRate();
  readonly drops = new FrameDropCounter();

  constructor(readonly capacity = 300) {
    for (const s of FRAME_STAGES) this.stages.set(s, new RollingStats(capacity));
  }

  record(stage: FrameStage, ms: number): void {
    this.stages.get(stage)!.push(ms);
  }

  summaries(): Record<FrameStage, StatSummary> {
    const out = {} as Record<FrameStage, StatSummary>;
    for (const s of FRAME_STAGES) out[s] = this.stages.get(s)!.summary();
    return out;
  }

  /** Totaux cumulés depuis le début (somme et max) par étape */
  totals(): Record<FrameStage, { n: number; sumMs: number; maxMs: number }> {
    const out = {} as Record<FrameStage, { n: number; sumMs: number; maxMs: number }>;
    for (const s of FRAME_STAGES) {
      const r = this.stages.get(s)!;
      out[s] = { n: r.total, sumMs: r.sumAll, maxMs: r.total > 0 ? r.maxAll : 0 };
    }
    return out;
  }

  reset(): void {
    for (const r of this.stages.values()) r.reset();
    this.processedRate.reset();
    this.presentedRate.reset();
    this.drops.reset();
  }
}
