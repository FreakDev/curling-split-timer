import {
  applyHomography,
  buildSheetHomography,
  scaleCalibration,
  SHEET_CONSTANTS,
  type CalibrationPoints,
  type Mat3,
} from './geometry';

/**
 * Accès à l'image pleine résolution de la caméra (la détection grossière travaille sur une image réduite).
 * `getRegion` recopie le rectangle (x, y, w, h) de l'image pleine résolution, mis à l'échelle en outW × outH (RGBA).
 */
export interface HdFrameSource {
  readonly width: number;
  readonly height: number;
  getRegion(x: number, y: number, w: number, h: number, outW: number, outH: number): Uint8ClampedArray | null;
}

/**
 * Distance (m) entre le centre de la pierre et le point de sa base le plus proche de la caméra
 * qui reste visible : le bas de la pierre est arrondi, le bord de la bande de frottement (~6.5 cm du centre)
 * est le point au sol le plus avancé que l'on voit, quel que soit l'angle de la caméra.
 */
export const NEAR_EDGE_OFFSET_M = 0.07;

/** Demi-largeur (m) des zones haute définition autour des lignes */
const ZONE_HALF_WIDTH_M = 1.1;
/** Demi-longueur (m) des zones haute définition autour des lignes */
const ZONE_HALF_LENGTH_M = 1.1;
/** Nombre maximal de cellules par côté de la grille rectifiée */
const MAX_CELLS_PER_SIDE = 220;
/** Durée conservée des échantillons de zone (s) */
const SAMPLE_HISTORY_SEC = 1.0;
/** Durée conservée des mesures fines (s) */
const OBS_HISTORY_SEC = 2.5;
/** Taille maximale (pixels) d'une région lue dans l'image pleine résolution */
const MAX_REGION_PX = 360_000;

export interface RefinedObservation {
  t: number;
  /** Position Y (m) du centre de la pierre */
  centerY: number;
  centerX: number;
}

/** Description d'une zone haute définition (page de debug) */
export interface HdZoneDebugInfo {
  lineY: number;
  valid: boolean;
  /** Rectangle lu dans l'image pleine résolution (pixels natifs) */
  crop: { x: number; y: number; w: number; h: number };
  /** Taille de la région après réduction par le navigateur */
  out: { w: number; h: number };
  cells: { nx: number; ny: number; resM: number };
  lastSampleT: number | null;
  /** Pistes fines (positions du centre de la pierre, en mètres sur la glace) */
  tracks: RefinedObservation[][];
}

interface ZoneSample {
  t: number;
  rgb: Uint8Array;
}

/**
 * Zone rectifiée (vue de dessus en mètres) échantillonnée dans l'image pleine résolution autour d'une ligne.
 * La pierre y est mesurée sans hypothèse de couleur : changement de luminance (granit sombre ou clair)
 * ou de chromaticité (n'importe quelle teinte) par rapport à la même zone un instant plus tôt.
 */
class LineZone {
  readonly lineY: number;
  readonly valid: boolean;
  private readonly res: number;
  private readonly nx: number;
  private readonly ny: number;
  private readonly x0: number;
  private readonly y0: number;
  private readonly cropX: number;
  private readonly cropY: number;
  private readonly cropW: number;
  private readonly cropH: number;
  private readonly outW: number;
  private readonly outH: number;
  /** Coordonnées (pixels de la région extraite) de chaque cellule, -1 si hors image */
  private readonly lut: Float32Array;
  private samples: ZoneSample[] = [];
  tracks: RefinedObservation[][] = [];

  constructor(lineY: number, sheetToHd: Mat3, hdW: number, hdH: number) {
    this.lineY = lineY;
    const pa = applyHomography(sheetToHd, { x: 0, y: lineY - 0.1 });
    const pb = applyHomography(sheetToHd, { x: 0, y: lineY + 0.1 });
    const pc = applyHomography(sheetToHd, { x: 0.1, y: lineY });
    let res = 0.02;
    if (pa && pb && pc) {
      const pxPerM = Math.min(Math.hypot(pb.x - pa.x, pb.y - pa.y) / 0.2, Math.hypot(pc.x - pa.x, pc.y - pa.y) / 0.1);
      res = Math.max(0.008, Math.min(0.035, 0.8 / Math.max(1e-3, pxPerM)));
    }
    res = Math.max(res, (2 * ZONE_HALF_LENGTH_M) / MAX_CELLS_PER_SIDE);
    this.res = res;
    this.nx = Math.ceil((2 * ZONE_HALF_WIDTH_M) / res);
    this.ny = Math.ceil((2 * ZONE_HALF_LENGTH_M) / res);
    this.x0 = -ZONE_HALF_WIDTH_M;
    this.y0 = lineY - ZONE_HALF_LENGTH_M;

    // Coordonnées image (indice pixel) de chaque cellule et boîte englobante
    const n = this.nx * this.ny;
    const u = new Float32Array(n);
    const v = new Float32Array(n);
    let minU = Infinity, minV = Infinity, maxU = -Infinity, maxV = -Infinity;
    let maxCellPx = 0;
    for (let j = 0; j < this.ny; j++) {
      const sy = this.y0 + (j + 0.5) * res;
      for (let i = 0; i < this.nx; i++) {
        const sx = this.x0 + (i + 0.5) * res;
        const p = applyHomography(sheetToHd, { x: sx, y: sy });
        const k = j * this.nx + i;
        if (!p || !Number.isFinite(p.x) || !Number.isFinite(p.y)) {
          u[k] = NaN;
          continue;
        }
        const pu = p.x - 0.5;
        const pv = p.y - 0.5;
        u[k] = pu;
        v[k] = pv;
        if (pu < -1 || pv < -1 || pu > hdW || pv > hdH) continue;
        if (pu < minU) minU = pu;
        if (pu > maxU) maxU = pu;
        if (pv < minV) minV = pv;
        if (pv > maxV) maxV = pv;
        if (i > 0 && j > 0 && (i & 3) === 0 && (j & 3) === 0) {
          const kl = k - 1;
          const kd = k - this.nx;
          if (Number.isFinite(u[kl]) && Number.isFinite(u[kd])) {
            maxCellPx = Math.max(maxCellPx, Math.hypot(pu - u[kl], pv - v[kl]), Math.hypot(pu - u[kd], pv - v[kd]));
          }
        }
      }
    }
    const cx = Math.max(0, Math.floor(minU) - 1);
    const cy = Math.max(0, Math.floor(minV) - 1);
    const cw = Math.min(hdW, Math.ceil(maxU) + 2) - cx;
    const ch = Math.min(hdH, Math.ceil(maxV) + 2) - cy;
    this.cropX = cx;
    this.cropY = cy;
    this.cropW = Math.max(0, cw);
    this.cropH = Math.max(0, ch);
    // Réduit la région extraite pour garder ~1 pixel par cellule là où l'image est la plus fine
    // Région extraite réduite pour garder ~1 pixel par cellule là où l'image est la plus fine
    // (la réduction par le navigateur moyenne les pixels : pas de repliement), et de taille bornée
    const f = Math.min(1, 1.2 / Math.max(1, maxCellPx), Math.sqrt(MAX_REGION_PX / Math.max(1, cw * ch)));
    this.outW = Math.max(1, Math.round(this.cropW * f));
    this.outH = Math.max(1, Math.round(this.cropH * f));
    const sx = this.cropW / this.outW;
    const sy = this.cropH / this.outH;
    this.lut = new Float32Array(2 * n);
    let inside = 0;
    for (let k = 0; k < n; k++) {
      const pu = u[k];
      if (!Number.isFinite(pu)) {
        this.lut[2 * k] = -1;
        continue;
      }
      const ou = (pu + 0.5 - cx) / sx - 0.5;
      const ov = (v[k] + 0.5 - cy) / sy - 0.5;
      if (ou < 0 || ov < 0 || ou > this.outW - 1 || ov > this.outH - 1) {
        this.lut[2 * k] = -1;
        continue;
      }
      this.lut[2 * k] = ou;
      this.lut[2 * k + 1] = ov;
      inside++;
    }
    this.valid = this.cropW >= 4 && this.cropH >= 4 && inside > n * 0.25;
  }

  reset(): void {
    this.samples = [];
    this.tracks = [];
  }

  debugInfo(): HdZoneDebugInfo {
    return {
      lineY: this.lineY,
      valid: this.valid,
      crop: { x: this.cropX, y: this.cropY, w: this.cropW, h: this.cropH },
      out: { w: this.outW, h: this.outH },
      cells: { nx: this.nx, ny: this.ny, resM: this.res },
      lastSampleT: this.samples.length > 0 ? this.samples[this.samples.length - 1].t : null,
      tracks: this.tracks.map((tr) => tr.map((o) => ({ ...o }))),
    };
  }

  /** Lit la zone dans l'image pleine résolution et la conserve dans l'historique court. */
  sample(hd: HdFrameSource, t: number): boolean {
    if (!this.valid) return false;
    const last = this.samples[this.samples.length - 1];
    if (last && t <= last.t) {
      if (t < last.t - 0.5) this.samples = [];
      else return true;
    }
    const data = hd.getRegion(this.cropX, this.cropY, this.cropW, this.cropH, this.outW, this.outH);
    if (!data || data.length < this.outW * this.outH * 4) return false;
    const n = this.nx * this.ny;
    const rgb = new Uint8Array(3 * n);
    const ow = this.outW;
    const lut = this.lut;
    const oh = this.outH;
    for (let k = 0; k < n; k++) {
      const fu = lut[2 * k];
      if (fu < 0) continue;
      const fv = lut[2 * k + 1];
      const iu = Math.min(ow - 2, fu | 0);
      const iv = Math.min(oh - 2, fv | 0);
      const au = fu - iu;
      const av = fv - iv;
      const o00 = (iv * ow + iu) * 4;
      const o01 = o00 + ow * 4;
      const w00 = (1 - au) * (1 - av), w10 = au * (1 - av), w01 = (1 - au) * av, w11 = au * av;
      for (let c = 0; c < 3; c++) {
        rgb[3 * k + c] = data[o00 + c] * w00 + data[o00 + 4 + c] * w10 + data[o01 + c] * w01 + data[o01 + 4 + c] * w11;
      }
    }
    this.samples.push({ t, rgb });
    while (this.samples.length > 2 && t - this.samples[0].t > SAMPLE_HISTORY_SEC) this.samples.shift();
    return true;
  }

  /**
   * Repère dans la dernière image échantillonnée tous les objets compacts nouvellement apparus
   * (par rapport à la même zone `refDelaySec` plus tôt) et mesure, pour chacun, le point de sa base
   * le plus proche de la caméra. Aucune hypothèse de couleur : un changement de luminance (granit sombre
   * ou clair sur glace, ou l'inverse sur un cercle foncé) ou de chromaticité (n'importe quelle teinte) suffit.
   * Retourne les centres de pierre estimés.
   */
  candidates(refDelaySec: number, camSide: number): RefinedObservation[] {
    const cur = this.samples[this.samples.length - 1];
    if (!cur) return [];
    let ref: ZoneSample | null = null;
    for (let s = this.samples.length - 2; s >= 0; s--) {
      if (cur.t - this.samples[s].t >= refDelaySec) {
        ref = this.samples[s];
        break;
      }
    }
    if (!ref) return [];

    const { res, nx, ny, x0, y0 } = this;
    const a = cur.rgb;
    const b = ref.rgb;
    const lut = this.lut;
    const runCells = Math.max(3, Math.ceil(0.07 / res));
    const fronts = new Float32Array(nx).fill(NaN);
    const isStone = (k: number): boolean => {
      if (lut[2 * k] < 0) return false;
      const r = a[3 * k] + 1, g = a[3 * k + 1] + 1, bl = a[3 * k + 2] + 1;
      const rr = b[3 * k] + 1, gr = b[3 * k + 1] + 1, br = b[3 * k + 2] + 1;
      const l = r + g + bl;
      const lr = rr + gr + br;
      const ratio = l / lr;
      if (ratio < 0.76 || ratio > 1.4) return true;
      const cd = Math.max(Math.abs(r / l - rr / lr), Math.abs(g / l - gr / lr), Math.abs(bl / l - br / lr));
      return cd > 0.05;
    };

    // Pour chaque colonne (x), premier objet « plein » (>= 7 cm) rencontré en venant du côté caméra
    for (let i = 0; i < nx; i++) {
      let run = 0;
      if (camSide > 0) {
        for (let j = ny - 1; j >= 0; j--) {
          if (isStone(j * nx + i)) {
            if (++run >= runCells) {
              fronts[i] = y0 + (j + run) * res;
              break;
            }
          } else run = 0;
        }
      } else {
        for (let j = 0; j < ny; j++) {
          if (isStone(j * nx + i)) {
            if (++run >= runCells) {
              fronts[i] = y0 + (j - run + 1) * res;
              break;
            }
          } else run = 0;
        }
      }
    }

    // Regroupe les colonnes voisines au front continu : un objet compact de 10 à 50 cm de large
    const out: RefinedObservation[] = [];
    const maxStep = Math.max(0.08, 3 * res);
    let i = 0;
    while (i < nx) {
      if (!Number.isFinite(fronts[i])) {
        i++;
        continue;
      }
      const start = i;
      i++;
      while (i < nx && Number.isFinite(fronts[i]) && Math.abs(fronts[i] - fronts[i - 1]) <= maxStep) i++;
      const end = i - 1;
      const widthM = (end - start + 1) * res;
      if (widthM < 0.08 || widthM > 0.5) continue;
      // Sommet de l'arc (point le plus proche de la caméra), robuste au bruit d'une colonne
      const ys: number[] = [];
      for (let c = start; c <= end; c++) ys.push(fronts[c] * camSide);
      ys.sort((p, q) => q - p);
      const apex = ys[Math.min(ys.length - 1, Math.max(1, Math.floor(ys.length * 0.1)))];
      let support = 0;
      let sumX = 0;
      for (let c = start; c <= end; c++) {
        if (apex - fronts[c] * camSide <= 0.05) {
          support++;
          sumX += c;
        }
      }
      if (support * res < 0.06) continue;
      const nearY = apex * camSide;
      out.push({
        t: cur.t,
        centerY: nearY - camSide * NEAR_EDGE_OFFSET_M,
        centerX: x0 + (sumX / support + 0.5) * res,
      });
    }
    return out;
  }

  /** Associe les objets de l'image aux pistes en cours (mouvement régulier vers l'avant). */
  addCandidates(cands: RefinedObservation[], t: number): void {
    this.tracks = this.tracks.filter((tr) => t - tr[tr.length - 1].t <= OBS_HISTORY_SEC);
    for (const tr of this.tracks) while (tr.length > 0 && t - tr[0].t > OBS_HISTORY_SEC) tr.shift();
    const used = new Set<RefinedObservation[]>();
    for (const c of cands) {
      let best: RefinedObservation[] | null = null;
      let bestD = Infinity;
      for (const tr of this.tracks) {
        if (used.has(tr)) continue;
        const last = tr[tr.length - 1];
        const dt = c.t - last.t;
        if (dt <= 0 || dt > 0.4) continue;
        let v = 2;
        if (tr.length >= 3) {
          const p = tr[Math.max(0, tr.length - 5)];
          if (last.t > p.t) v = (last.centerY - p.centerY) / (last.t - p.t);
        }
        const pred = last.centerY + v * dt;
        const dy = c.centerY - pred;
        const dx = c.centerX - last.centerX;
        const tolY = tr.length >= 3 ? 0.12 + 1.0 * dt : 0.35 + 3 * dt;
        if (Math.abs(dy) > tolY || Math.abs(dx) > 0.12 + 0.5 * dt) continue;
        const d = Math.abs(dy) + Math.abs(dx);
        if (d < bestD) {
          bestD = d;
          best = tr;
        }
      }
      if (best) {
        best.push(c);
        used.add(best);
      } else {
        this.tracks.push([c]);
      }
    }
    if (this.tracks.length > 12) {
      this.tracks.sort((p, q) => q[q.length - 1].t - p[p.length - 1].t);
      this.tracks.length = 12;
    }
  }

  /**
   * Instant de franchissement de la ligne par le centre de la pierre : régression linéaire robuste
   * sur la piste fine qui encadre la ligne, la plus proche de l'instant estimé par l'image réduite.
   */
  crossingTime(tHint: number, xHint: number, tMax = Infinity): FineCrossing | null {
    let best: FineCrossing | null = null;
    let bestScore = Infinity;
    // Une piste peut être coupée juste sur la ligne (pierre peu contrastée sur un cercle) :
    // on essaie aussi de raccorder deux pistes successives compatibles avec un mouvement régulier
    const cands: RefinedObservation[][] = [...this.tracks];
    for (const a of this.tracks) {
      if (a.length < 3) continue;
      const la = a[a.length - 1];
      const pa = a[Math.max(0, a.length - 5)];
      const va = la.t > pa.t ? (la.centerY - pa.centerY) / (la.t - pa.t) : 0;
      if (va < 0.3) continue;
      for (const b of this.tracks) {
        if (b === a || b.length < 3) continue;
        const fb = b[0];
        const gap = fb.t - la.t;
        if (gap <= 0 || gap > 0.5) continue;
        if (Math.abs(fb.centerY - (la.centerY + va * gap)) > 0.12 + 0.4 * gap) continue;
        if (Math.abs(fb.centerX - la.centerX) > 0.2) continue;
        cands.push([...a, ...b]);
      }
    }
    for (const tr of cands) {
      const c = fitCrossing(tr.filter((o) => o.t <= tMax), this.lineY);
      if (!c) continue;
      const score = Math.abs(c.t - tHint) + 2 * Math.abs(c.x - xHint) + c.rms * 5;
      if (score < bestScore) {
        bestScore = score;
        best = c;
      }
    }
    return best;
  }

  /** Position Y la plus avancée d'une piste fine récente proche de x */
  leadingY(t: number, xHint: number): number | null {
    let y: number | null = null;
    for (const tr of this.tracks) {
      const o = tr[tr.length - 1];
      if (tr.length < 3 || t - o.t > 0.2 || Math.abs(o.centerX - xHint) > 0.4) continue;
      if (y === null || o.centerY > y) y = o.centerY;
    }
    return y;
  }

  lastObsTime(xHint: number): number {
    let tl = -Infinity;
    for (const tr of this.tracks) {
      const o = tr[tr.length - 1];
      if (tr.length >= 3 && Math.abs(o.centerX - xHint) <= 0.4) tl = Math.max(tl, o.t);
    }
    return tl;
  }
}

export interface FineCrossing {
  t: number;
  x: number;
  n: number;
  rms: number;
  speed: number;
}

function fitCrossing(track: RefinedObservation[], L: number): FineCrossing | null {
  let pts = track.filter((o) => o.centerY >= L - 0.8 && o.centerY <= L + 0.8);
  for (let iter = 0; iter < 3; iter++) {
    const n = pts.length;
    if (n < 4) return null;
    let st = 0, sy = 0, sx = 0;
    for (const p of pts) {
      st += p.t;
      sy += p.centerY;
      sx += p.centerX;
    }
    const mt = st / n, my = sy / n;
    let num = 0, den = 0;
    for (const p of pts) {
      num += (p.t - mt) * (p.centerY - my);
      den += (p.t - mt) ** 2;
    }
    if (den <= 0) return null;
    const v = num / den;
    // Une pierre lancée franchit les lignes à plus de ~0.8 m/s (le lanceur et les pieds sont plus lents)
    if (v < 0.8 || v > 8) return null;
    const resid = pts.map((p) => Math.abs(p.centerY - (my + v * (p.t - mt))));
    const sorted = [...resid].sort((x, y) => x - y);
    const tol = Math.max(0.05, 3 * sorted[Math.floor(n / 2)]);
    const kept = pts.filter((_, k) => resid[k] <= tol);
    if (kept.length === n || iter === 2) {
      const yMin = Math.min(...pts.map((p) => p.centerY));
      const yMax = Math.max(...pts.map((p) => p.centerY));
      const rms = Math.sqrt(pts.reduce((acc, p) => acc + (p.centerY - (my + v * (p.t - mt))) ** 2, 0) / n);
      // La ligne doit être encadrée par les mesures, ou toute proche d'une série longue et régulière
      const ext = Math.max(yMin - L, L - yMax);
      if (ext > (n >= 6 && rms <= 0.05 ? 0.35 : 0.12)) return null;
      return { t: mt + (L - my) / v, x: sx / n, n, rms, speed: v };
    }
    pts = kept;
  }
  return null;
}

/**
 * Suivi haute définition de la pierre autour de la back line et de la hog line.
 * La détection grossière (image réduite) valide le lancer ; ici on mesure finement la position des objets
 * en mouvement dans l'image pleine résolution, en coordonnées glace (mètres), pour dater les franchissements.
 */
export class HdLineRefiner {
  private zones: LineZone[] = [];
  private key = '';
  /** +1 si la caméra est du côté de la hog line (cas normal), -1 si elle filme depuis derrière le hack */
  private camSide = 1;

  configure(cal: CalibrationPoints | null, hdW: number, hdH: number): boolean {
    if (!cal) {
      this.zones = [];
      this.key = '';
      return false;
    }
    const key = `${hdW}x${hdH}:${JSON.stringify(cal)}`;
    if (key === this.key) return this.zones.length > 0;
    this.key = key;
    this.zones = [];
    const h = buildSheetHomography(scaleCalibration(cal, hdW, hdH));
    if (!h) return false;
    const m = h.sheetToImage;
    // La profondeur (dénominateur de l'homographie) diminue vers la caméra
    const wMid = m[7] * 2 + m[8];
    const dW = m[7] * Math.sign(wMid || 1);
    this.camSide = dW < 0 ? 1 : -1;
    for (const y of [SHEET_CONSTANTS.Y_BACK_M, SHEET_CONSTANTS.Y_HOG_M]) {
      this.zones.push(new LineZone(y, m, hdW, hdH));
    }
    return true;
  }

  getCamSide(): number {
    return this.camSide;
  }

  reset(): void {
    for (const z of this.zones) z.reset();
  }

  debugZones(): HdZoneDebugInfo[] {
    return this.zones.map((z) => z.debugInfo());
  }

  private zone(lineY: number): LineZone | null {
    return this.zones.find((z) => z.lineY === lineY && z.valid) ?? null;
  }

  /** Échantillonne la zone de la ligne et y mesure les objets en mouvement. */
  update(lineY: number, hd: HdFrameSource, t: number, speedHint: number): void {
    const z = this.zone(lineY);
    if (!z || !z.sample(hd, t)) return;
    const delay = Math.max(0.12, Math.min(0.6, 0.45 / Math.max(0.6, speedHint)));
    z.addCandidates(z.candidates(delay, this.camSide), t);
  }

  crossingTime(lineY: number, tHint: number, xHint: number, tMax = Infinity): FineCrossing | null {
    return this.zone(lineY)?.crossingTime(tHint, xHint, tMax) ?? null;
  }

  /** Vrai si une piste fine proche de x a dépassé la ligne d'au moins `marginM` */
  hasPassed(lineY: number, t: number, xHint: number, marginM: number): boolean {
    const y = this.zone(lineY)?.leadingY(t, xHint);
    return y !== null && y !== undefined && y >= lineY + marginM;
  }

  /** Temps écoulé depuis la dernière mesure fine (piste établie) près de x */
  obsAge(lineY: number, t: number, xHint: number): number {
    const z = this.zone(lineY);
    return z ? t - z.lastObsTime(xHint) : Infinity;
  }
}
