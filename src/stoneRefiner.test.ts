import { describe, expect, it } from 'vitest';
import {
  applyHomography,
  buildSheetHomography,
  scaleCalibration,
  SHEET_CONSTANTS,
  type CalibrationPoints,
} from './geometry';
import { NEAR_EDGE_OFFSET_M, type HdFrameSource } from './stoneRefiner';
import { SplitTracker } from './tracker';

/**
 * Glace synthétique rendue en pleine résolution (HD) puis réduite d'un facteur 4 pour la détection grossière,
 * comme dans l'application (image réduite + accès à l'image caméra pleine résolution autour des lignes).
 */
interface Scene {
  hdW: number;
  hdH: number;
  sheetX: Float32Array;
  sheetY: Float32Array;
  base: Uint8ClampedArray;
}

const DIV = 4;

function buildScene(cal: CalibrationPoints, hdW: number, hdH: number): Scene {
  const hom = buildSheetHomography(scaleCalibration(cal, hdW, hdH))!;
  const n = hdW * hdH;
  const sheetX = new Float32Array(n);
  const sheetY = new Float32Array(n);
  const base = new Uint8ClampedArray(n * 4);
  const { HOUSE_RADIUS_M, EIGHT_FOOT_RADIUS_M, FOUR_FOOT_RADIUS_M, Y_HOG_M, Y_BACK_M, SHEET_HALF_WIDTH_M } =
    SHEET_CONSTANTS;
  for (let py = 0; py < hdH; py++) {
    for (let px = 0; px < hdW; px++) {
      const k = py * hdW + px;
      // Centre du pixel HD (convention : coordonnée normalisée × taille = indice + 0.5)
      const s = applyHomography(hom.imageToSheet, { x: px + 0.5, y: py + 0.5 });
      let r = 232, g = 238, b = 244;
      if (s) {
        sheetX[k] = s.x;
        sheetY[k] = s.y;
        if (Math.abs(s.x) <= SHEET_HALF_WIDTH_M && s.y >= -4 && s.y <= 9) {
          const d = Math.hypot(s.x, s.y);
          if (d <= HOUSE_RADIUS_M && d > EIGHT_FOOT_RADIUS_M) [r, g, b] = [40, 95, 205];
          else if (d <= FOUR_FOOT_RADIUS_M && d > 0.15) [r, g, b] = [205, 40, 45];
          if (Math.abs(s.y - Y_HOG_M) <= 0.05 || Math.abs(s.y - Y_BACK_M) <= 0.01) [r, g, b] = [200, 40, 40];
          if (Math.abs(s.x) <= 0.006) [r, g, b] = [60, 60, 60];
        }
      } else {
        sheetX[k] = NaN;
        sheetY[k] = NaN;
      }
      base[4 * k] = r;
      base[4 * k + 1] = g;
      base[4 * k + 2] = b;
      base[4 * k + 3] = 255;
    }
  }
  return { hdW, hdH, sheetX, sheetY, base };
}

interface StoneLook {
  granite: [number, number, number];
  handle: [number, number, number];
}

/**
 * Pierre vue de biais : base au sol (centre cx, cy) et corps « étalé » vers l'arrière (loin de la caméra)
 * comme le fait la projection de sa hauteur sur la glace. Le point de la base le plus proche de la caméra
 * est à NEAR_EDGE_OFFSET_M devant le centre. La poignée colorée est sur le dessus, donc projetée derrière.
 */
function renderFrame(
  scene: Scene,
  stone: { cx: number; cy: number; look: StoneLook; thrower: boolean } | null,
): Uint8ClampedArray {
  const out = new Uint8ClampedArray(scene.base);
  if (!stone) return out;
  const { cx, cy, look } = stone;
  const n = scene.hdW * scene.hdH;
  const front = cy + NEAR_EDGE_OFFSET_M;
  for (let k = 0; k < n; k++) {
    const x = scene.sheetX[k];
    const y = scene.sheetY[k];
    if (!(y <= front + 0.01) || y < cy - 2.2 || Math.abs(x - cx) > 0.6) continue;
    const dx = x - cx;
    let col: [number, number, number] | null = null;
    // Corps : arc avant de rayon 0.145 m dont le sommet est le bord visible de la base, étalé sur 0.45 m
    const arcY = front - 0.145 + Math.sqrt(Math.max(0, 0.145 * 0.145 - dx * dx));
    if (Math.abs(dx) <= 0.145 && y <= arcY && y >= front - 0.55) col = look.granite;
    // Poignée sur le dessus (projetée derrière le corps)
    if (Math.abs(dx) <= 0.06 && y <= front - 0.3 && y >= front - 0.5) col = look.handle;
    // Lanceur derrière (plus haut, donc étalé encore plus loin de la caméra)
    if (stone.thrower && Math.abs(dx) <= 0.3 && y <= front - 0.6 && y >= front - 2.0) col = [30, 34, 48];
    if (col) {
      out[4 * k] = col[0];
      out[4 * k + 1] = col[1];
      out[4 * k + 2] = col[2];
    }
  }
  return out;
}

function downsample(src: Uint8ClampedArray, w: number, h: number): Uint8ClampedArray {
  const lw = w / DIV, lh = h / DIV;
  const out = new Uint8ClampedArray(lw * lh * 4);
  for (let y = 0; y < lh; y++) {
    for (let x = 0; x < lw; x++) {
      let r = 0, g = 0, b = 0;
      for (let dy = 0; dy < DIV; dy++) {
        let o = ((y * DIV + dy) * w + x * DIV) * 4;
        for (let dx = 0; dx < DIV; dx++, o += 4) {
          r += src[o];
          g += src[o + 1];
          b += src[o + 2];
        }
      }
      const q = (y * lw + x) * 4;
      out[q] = r / (DIV * DIV);
      out[q + 1] = g / (DIV * DIV);
      out[q + 2] = b / (DIV * DIV);
      out[q + 3] = 255;
    }
  }
  return out;
}

function hdSource(full: Uint8ClampedArray, w: number, h: number): HdFrameSource {
  return {
    width: w,
    height: h,
    getRegion(x, y, rw, rh, ow, oh) {
      // Moyenne de boîte, comme drawImage avec lissage
      const out = new Uint8ClampedArray(ow * oh * 4);
      const sx = rw / ow, sy = rh / oh;
      for (let j = 0; j < oh; j++) {
        const ya = Math.floor(y + j * sy), yb = Math.max(ya + 1, Math.ceil(y + (j + 1) * sy));
        for (let i = 0; i < ow; i++) {
          const xa = Math.floor(x + i * sx), xb = Math.max(xa + 1, Math.ceil(x + (i + 1) * sx));
          let r = 0, g = 0, b = 0, n = 0;
          for (let yy = ya; yy < Math.min(h, yb); yy++) {
            for (let xx = xa; xx < Math.min(w, xb); xx++) {
              const o = (yy * w + xx) * 4;
              r += full[o];
              g += full[o + 1];
              b += full[o + 2];
              n++;
            }
          }
          const q = (j * ow + i) * 4;
          out[q] = r / n;
          out[q + 1] = g / n;
          out[q + 2] = b / n;
          out[q + 3] = 255;
        }
      }
      return out;
    },
  };
}

/**
 * Simule un lancer à vitesse constante. Retourne le split, les instants mesurés et les instants exacts
 * (centre de la pierre sur la back line et sur la hog line).
 */
function simulateThrow(
  scene: Scene,
  cal: CalibrationPoints,
  look: StoneLook,
  opts: { split: number; useHd: boolean; t0?: number },
) {
  const tracker = new SplitTracker({ bgLearnRate: 0 });
  tracker.setCalibration(cal);
  const { hdW, hdH } = scene;
  const lw = hdW / DIV, lh = hdH / DIV;
  const empty = renderFrame(scene, null);
  const fps = 30;
  const { Y_BACK_M, Y_HOG_M, SPLIT_DISTANCE_M } = SHEET_CONSTANTS;
  const v = SPLIT_DISTANCE_M / opts.split;
  // Instant (non aligné sur les images) où le centre passe la back line
  const tCrossBack = (opts.t0 ?? 1.0) + 0.0137;
  const yAt = (t: number) => Y_BACK_M + v * (t - tCrossBack);
  let completed: { splitSec: number; tBack: number; tHog: number } | null = null;
  for (let f = 0; f < 30 * 7; f++) {
    const t = f / fps;
    let cy = t < tCrossBack - 0.8 ? yAt(tCrossBack - 0.8) : yAt(t);
    if (t < 0.3) cy = NaN;
    const frame = Number.isFinite(cy) && cy < 8.5
      ? renderFrame(scene, { cx: 0.04, cy, look, thrower: cy < 3.5 })
      : empty;
    const low = downsample(frame, hdW, hdH);
    if (f === 0) tracker.captureBackground(low, lw, lh);
    const r = tracker.processFrame(low, lw, lh, t, opts.useHd ? hdSource(frame, hdW, hdH) : undefined);
    if (r.completedSplit && !completed) completed = r.completedSplit;
  }
  return { completed, tBackTrue: tCrossBack, tHogTrue: tCrossBack + (Y_HOG_M - Y_BACK_M) / v };
}

const DARK: StoneLook = { granite: [78, 82, 92], handle: [200, 30, 35] };

describe('Suivi haute définition de la pierre autour des lignes', () => {
  // Caméra basse après la hog line, décalée sur le côté (perspective forte : peu de pixels à la back line)
  const hdW = 720, hdH = 1280;
  const cal: CalibrationPoints = {
    backCenter: { x: 0.30, y: 0.30 },
    houseLeft: { x: 0.12, y: 0.335 },
    houseRight: { x: 0.53, y: 0.305 },
    hogCenter: { x: 0.70, y: 0.72 },
  };
  const scene = buildScene(cal, hdW, hdH);

  it('date la back line et la hog line à moins de 30 ms avec l\'image pleine résolution', () => {
    const r = simulateThrow(scene, cal, DARK, { split: 3.8, useHd: true });
    expect(r.completed).not.toBeNull();
    expect(Math.abs(r.completed!.tBack - r.tBackTrue)).toBeLessThan(0.03);
    expect(Math.abs(r.completed!.tHog - r.tHogTrue)).toBeLessThan(0.03);
    expect(Math.abs(r.completed!.splitSec - 3.8)).toBeLessThan(0.03);
  });

  it('reste précis quelle que soit la couleur de la poignée et du granit', () => {
    const looks: Record<string, StoneLook> = {
      rouge: { granite: [80, 80, 86], handle: [210, 30, 30] },
      jaune: { granite: [80, 80, 86], handle: [240, 210, 30] },
      bleu: { granite: [70, 76, 96], handle: [30, 60, 220] },
      vert: { granite: [86, 96, 84], handle: [30, 170, 60] },
      granitClair: { granite: [160, 160, 158], handle: [240, 210, 30] },
    };
    for (const [name, look] of Object.entries(looks)) {
      const r = simulateThrow(scene, cal, look, { split: 3.5, useHd: true });
      expect(r.completed, name).not.toBeNull();
      // Granit clair : contraste faible avec la glace, tolérance plus large (le bord avant est moins net)
      expect(Math.abs(r.completed!.splitSec - 3.5), name).toBeLessThan(name === 'granitClair' ? 0.07 : 0.03);
    }
  });

  it('reste précis caméra retournée en miroir ou téléphone en paysage', () => {
    const mirror: CalibrationPoints = {
      backCenter: { x: 1 - cal.backCenter.x, y: cal.backCenter.y },
      houseLeft: { x: 1 - cal.houseLeft.x, y: cal.houseLeft.y },
      houseRight: { x: 1 - cal.houseRight.x, y: cal.houseRight.y },
      hogCenter: { x: 1 - cal.hogCenter.x, y: cal.hogCenter.y },
    };
    const rm = simulateThrow(buildScene(mirror, hdW, hdH), mirror, DARK, { split: 3.2, useHd: true });
    expect(rm.completed).not.toBeNull();
    expect(Math.abs(rm.completed!.splitSec - 3.2)).toBeLessThan(0.03);

    // Rotation de 90° (paysage) : (x, y) -> (1 - y, x)
    const rot = (p: { x: number; y: number }) => ({ x: 1 - p.y, y: p.x });
    const land: CalibrationPoints = {
      backCenter: rot(cal.backCenter),
      houseLeft: rot(cal.houseLeft),
      houseRight: rot(cal.houseRight),
      hogCenter: rot(cal.hogCenter),
    };
    const rl = simulateThrow(buildScene(land, hdH, hdW), land, DARK, { split: 4.1, useHd: true });
    expect(rl.completed).not.toBeNull();
    expect(Math.abs(rl.completed!.splitSec - 4.1)).toBeLessThan(0.03);
  });

  it('sans image pleine résolution, le chronométrage sur image réduite fonctionne toujours', () => {
    const r = simulateThrow(scene, cal, DARK, { split: 3.8, useHd: false });
    expect(r.completed).not.toBeNull();
    expect(Math.abs(r.completed!.splitSec - 3.8)).toBeLessThan(0.25);
  });

  it('ne chronomètre rien sur une glace vide, même avec l\'image pleine résolution', () => {
    const tracker = new SplitTracker({ bgLearnRate: 0 });
    tracker.setCalibration(cal);
    const empty = renderFrame(scene, null);
    const low = downsample(empty, hdW, hdH);
    tracker.captureBackground(low, hdW / DIV, hdH / DIV);
    for (let f = 0; f < 60; f++) {
      const r = tracker.processFrame(low, hdW / DIV, hdH / DIV, f / 30, hdSource(empty, hdW, hdH));
      expect(r.completedSplit).toBeNull();
      expect(r.state).toBe('READY');
    }
  });
});
