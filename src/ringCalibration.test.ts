import { execFileSync } from 'node:child_process';
import { existsSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';
import { autoCalibrateFromFrame, autoCalibrateFromFrames, fuseRingResults, type RgbaFrame } from './autoCalibrate';
import {
  computeHomographyMatrix,
  invertMat3,
  SHEET_CONSTANTS,
  SHEET_WORLD_ANCHORS,
  type CalibrationKey,
  type CalibrationPoints,
  type Mat3,
} from './geometry';
import { calibrateFrameRings } from './ringCalibration';

const KEYS: CalibrationKey[] = ['backCenter', 'hogCenter', 'houseLeft', 'houseRight'];
const { HOUSE_RADIUS_M: R12, EIGHT_FOOT_RADIUS_M: R8, FOUR_FOOT_RADIUS_M: R4, Y_HOG_M, Y_BACK_M } = SHEET_CONSTANTS;

// ---------------------------------------------------------------------------------------------
// Mesure d'erreur (même protocole que l'étude) : à la verticale du point de référence, écart entre
// le bord arrière modèle de l'anneau 12 pieds (resp. l'axe modèle de la hog line) et la vérité terrain,
// converti en cm le long de la piste ; erreur de split = (eHog - eBack) / vitesse moyenne (2,35 m/s).

function ap(m: Mat3, x: number, y: number): [number, number] {
  const w = m[6] * x + m[7] * y + m[8];
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w];
}

function interpAt(pts: Array<[number, number]>, x: number): number {
  const s = [...pts].sort((a, b) => a[0] - b[0]);
  if (x <= s[0][0]) return s[0][1];
  if (x >= s[s.length - 1][0]) return s[s.length - 1][1];
  let k = 0;
  while (s[k + 1][0] < x) k++;
  return s[k][1] + ((s[k + 1][1] - s[k][1]) * (x - s[k][0])) / (s[k + 1][0] - s[k][0]);
}

const yBack = (m: Mat3, x: number, R = R12) =>
  interpAt(
    Array.from({ length: 2000 }, (_, i) => {
      const t = -Math.PI * 0.85 + (Math.PI * 0.7 * i) / 1999;
      return ap(m, R * Math.cos(t), R * Math.sin(t));
    }),
    x,
  );
const yLine = (m: Mat3, x: number, Y: number) =>
  interpAt(
    Array.from({ length: 50 }, (_, i) => ap(m, -4 + (8 * i) / 49, Y)),
    x,
  );

interface GroundTruth {
  back: { x: number; y: number };
  hog: { x: number; y: number };
}

function calibrationError(points: CalibrationPoints, gt: GroundTruth, w: number, h: number) {
  const m = computeHomographyMatrix(
    KEYS.map((k) => SHEET_WORLD_ANCHORS[k]),
    KEYS.map((k) => ({ x: points[k].x * w - 0.5, y: points[k].y * h - 0.5 })),
  )!;
  const db = yBack(m, gt.back.x) - gt.back.y;
  const dh = yLine(m, gt.hog.x, Y_HOG_M) - gt.hog.y;
  const sb = (yBack(m, gt.back.x, R12 + 0.1) - yBack(m, gt.back.x)) / 0.1;
  const sh = (yLine(m, gt.hog.x, Y_HOG_M + 0.1) - yLine(m, gt.hog.x, Y_HOG_M)) / 0.1;
  const eBackCm = (db / sb) * 100;
  const eHogCm = (dh / sh) * 100;
  return { eBackCm, eHogCm, splitMs: ((eHogCm - eBackCm) / 100 / 2.35) * 1000 };
}

// ---------------------------------------------------------------------------------------------
// Variantes de couleur : rotation de teinte (anneaux bleus -> rouges, verts...) et désaturation

function recolor(src: RgbaFrame, hueDeg: number, sat: number): RgbaFrame {
  const out = new Uint8ClampedArray(src.data.length);
  const c = Math.cos((hueDeg * Math.PI) / 180);
  const s = Math.sin((hueDeg * Math.PI) / 180);
  for (let i = 0; i < src.data.length; i += 4) {
    const r = src.data[i];
    const g = src.data[i + 1];
    const b = src.data[i + 2];
    // YIQ : rotation de la chrominance (I, Q) et mise à l'échelle de la saturation, luminance conservée
    const y = 0.299 * r + 0.587 * g + 0.114 * b;
    const ii = 0.596 * r - 0.274 * g - 0.322 * b;
    const q = 0.211 * r - 0.523 * g + 0.312 * b;
    const i2 = (ii * c - q * s) * sat;
    const q2 = (ii * s + q * c) * sat;
    out[i] = y + 0.956 * i2 + 0.621 * q2;
    out[i + 1] = y - 0.272 * i2 - 0.647 * q2;
    out[i + 2] = y - 1.106 * i2 + 1.703 * q2;
    out[i + 3] = 255;
  }
  return { data: out, width: src.width, height: src.height };
}

// ---------------------------------------------------------------------------------------------
// Glace synthétique (toujours exécuté) : la calibration retrouve la perspective connue, quelle que soit la couleur

function renderSheet(
  W: number,
  H: number,
  sheetToImage: Mat3,
  colors: { ring12: number[]; ring4: number[]; hog: number[] },
): RgbaFrame {
  const inv = invertMat3(sheetToImage)!;
  const data = new Uint8ClampedArray(W * H * 4);
  const ice = [222, 228, 232];
  const sub = [0.25, 0.75];
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const acc = [0, 0, 0];
      for (const sy of sub) {
        for (const sx of sub) {
          const [wx, wy] = ap(inv, x + sx - 0.5 + 0.5, y + sy - 0.5 + 0.5);
          const r = Math.hypot(wx, wy);
          let col = ice;
          if (Math.abs(wx) > 2.2) col = [90, 90, 95]; // bords de piste
          else if (r < R12 && r >= R8) col = colors.ring12;
          else if (r < R4 && r >= 0.1524) col = colors.ring4;
          else if (Math.abs(wy - Y_HOG_M) < 0.051) col = colors.hog;
          else if (Math.abs(wx) < 0.006 && wy > Y_BACK_M - 1 && wy < Y_HOG_M) col = [175, 178, 182];
          else if (Math.abs(wy) < 0.006 || Math.abs(wy - Y_BACK_M) < 0.006) col = [175, 178, 182];
          acc[0] += col[0];
          acc[1] += col[1];
          acc[2] += col[2];
        }
      }
      const o = (y * W + x) * 4;
      data[o] = acc[0] / 4;
      data[o + 1] = acc[1] / 4;
      data[o + 2] = acc[2] / 4;
      data[o + 3] = 255;
    }
  }
  return { data, width: W, height: H };
}

describe('auto-calibration par les anneaux (glace synthétique)', () => {
  const W = 540;
  const H = 960;
  // Caméra basse et décalée : repères connus (normalisés)
  const truth: CalibrationPoints = {
    backCenter: { x: 0.36, y: 0.415 },
    hogCenter: { x: 0.8, y: 0.56 },
    houseLeft: { x: 0.18, y: 0.435 },
    houseRight: { x: 0.62, y: 0.428 },
  };
  const sheetToImage = computeHomographyMatrix(
    KEYS.map((k) => SHEET_WORLD_ANCHORS[k]),
    KEYS.map((k) => ({ x: truth[k].x * W, y: truth[k].y * H })),
  )!;
  const palettes: Record<string, { ring12: number[]; ring4: number[]; hog: number[] }> = {
    'bleu/rouge': { ring12: [40, 80, 185], ring4: [200, 40, 45], hog: [200, 40, 45] },
    'vert/jaune': { ring12: [40, 150, 60], ring4: [225, 200, 40], hog: [40, 150, 60] },
    'noir/gris': { ring12: [45, 45, 48], ring4: [120, 120, 120], hog: [45, 45, 48] },
  };
  for (const [name, colors] of Object.entries(palettes)) {
    it(`retrouve les 4 repères à moins d'un pixel (${name})`, () => {
      const frame = renderSheet(W, H, sheetToImage, colors);
      const r = calibrateFrameRings(frame.data, W, H);
      expect(r).not.toBeNull();
      expect(r!.centerLine).toBe(true);
      for (const k of KEYS) {
        expect(Math.abs(r!.points[k].x - truth[k].x) * W).toBeLessThan(1.5);
        expect(Math.abs(r!.points[k].y - truth[k].y) * H).toBeLessThan(1.5);
      }
    }, 20000);
  }
});

// ---------------------------------------------------------------------------------------------
// Vidéos réelles 4K (samples/, non versionnés) : vérité terrain mesurée sur l'image 4K (étude de calibration)

const sample = (name: string) => resolve(__dirname, `../samples/${name}.mp4`);

/** Vérité terrain en pixels de l'image 4K portrait (2160 x 3840) */
const GT_4K: Record<string, GroundTruth> = {
  PXL_20261219_204707942_throw_01: {
    back: { x: 820.9396612600196, y: 1583.94240617977 },
    hog: { x: 1742.925838764543, y: 2128.1742061416962 },
  },
  PXL_20261219_205449468_throw_01: {
    back: { x: 1411.4437856639536, y: 1877.095449121956 },
    hog: { x: 752.8350976543004, y: 2228.8210974209583 },
  },
  PXL_20261219_205449468_throw_04: {
    back: { x: 1412.7136302639, y: 1877.30999473056 },
    hog: { x: 754.1329810061902, y: 2229.8927944477423 },
  },
};
const TIMES = [0, 1.5, 3, 5, 7];
const fmt = (e: { eBackCm: number; eHogCm: number; splitMs: number }) =>
  `back ${e.eBackCm.toFixed(1)} cm, hog ${e.eHogCm.toFixed(1)} cm, split ${e.splitMs.toFixed(0)} ms`;
// Détail des erreurs (CALIB_REPORT=1 npx vitest run src/ringCalibration.test.ts)
const report = (line: string) => {
  if (process.env.CALIB_REPORT) console.info(line);
};

function decodeFrameAt(path: string, t: number, w: number, h: number): RgbaFrame {
  const raw = execFileSync(
    'ffmpeg',
    ['-v', 'error', '-ss', String(t), '-i', path, '-frames:v', '1', '-vf', `scale=${w}:${h}:flags=area`, '-f', 'rawvideo', '-pix_fmt', 'rgba', 'pipe:1'],
    { maxBuffer: 64 * 1024 * 1024 },
  );
  return { data: new Uint8ClampedArray(raw.buffer, raw.byteOffset, w * h * 4), width: w, height: h };
}

const allSamples = Object.keys(GT_4K).every((n) => existsSync(sample(n)));

describe.skipIf(!allSamples)('auto-calibration par les anneaux sur vidéos réelles 4K', () => {
  const cache = new Map<string, RgbaFrame[]>();
  const framesOf = (name: string) => {
    if (!cache.has(name)) cache.set(name, TIMES.map((t) => decodeFrameAt(sample(name), t, 540, 960)));
    return cache.get(name)!;
  };

  for (const name of Object.keys(GT_4K)) {
    it(`${name} : back < 8 cm, hog < 2,5 cm, split < 40 ms, nettement mieux que l'ancienne méthode`, () => {
      const frames = framesOf(name);
      const res = autoCalibrateFromFrames(frames);
      expect(res.method).toBe('rings');
      expect(res.confidence).toBeGreaterThan(0.5);
      const e = calibrationError(res.points, GT_4K[name], 2160, 3840);
      expect(Math.abs(e.eBackCm)).toBeLessThan(8);
      expect(Math.abs(e.eHogCm)).toBeLessThan(2.5);
      expect(Math.abs(e.splitMs)).toBeLessThan(40);

      // Ancienne méthode (une image 270x480) sur la même scène
      const small = decodeFrameAt(sample(name), 0, 270, 480);
      const old = calibrationError(autoCalibrateFromFrame(small.data, 270, 480).points, GT_4K[name], 2160, 3840);
      report(`${name} | nouvelle ${fmt(e)} | ancienne ${fmt(old)}`);
      expect(Math.abs(e.eBackCm)).toBeLessThan(Math.abs(old.eBackCm) / 2);
    }, 60000);
  }

  // Indépendance à la couleur : anneaux bleus devenus rouges, verts ou jaunes, puis quasi gris
  const variants: Array<{ label: string; hue: number; sat: number; back: number; split: number }> = [
    { label: 'teinte +120° (anneaux rouges)', hue: 120, sat: 1, back: 12, split: 50 },
    { label: 'teinte +180° (anneaux jaunes)', hue: 180, sat: 1, back: 12, split: 50 },
    { label: 'teinte +60° (anneaux verts)', hue: 60, sat: 1, back: 12, split: 50 },
    { label: 'teinte -120° (anneaux magenta)', hue: -120, sat: 1, back: 12, split: 50 },
    { label: 'saturation 30 %', hue: 0, sat: 0.3, back: 15, split: 60 },
    { label: 'niveaux de gris', hue: 0, sat: 0, back: 15, split: 60 },
  ];
  for (const v of variants) {
    it(`reste précise en ${v.label}`, () => {
      for (const name of Object.keys(GT_4K)) {
        const frames = framesOf(name).map((f) => recolor(f, v.hue, v.sat));
        const res = autoCalibrateFromFrames(frames);
        expect(res.method).toBe('rings');
        const e = calibrationError(res.points, GT_4K[name], 2160, 3840);
        report(`${v.label} | ${name} | ${fmt(e)}`);
        expect(Math.abs(e.eBackCm)).toBeLessThan(v.back);
        expect(Math.abs(e.eHogCm)).toBeLessThan(2.5);
        expect(Math.abs(e.splitMs)).toBeLessThan(v.split);
      }
    }, 120000);
  }

  it('détecte un déplacement de caméra pendant la capture et garde la position finale', () => {
    const frames = framesOf('PXL_20261219_204707942_throw_01');
    // Les 3 dernières images sont décalées de 12 px vers le bas (téléphone qui glisse)
    const shift = (f: RgbaFrame, dy: number): RgbaFrame => {
      const out = new Uint8ClampedArray(f.data.length);
      const row = f.width * 4;
      out.set(f.data.subarray(0, f.data.length - dy * row), dy * row);
      out.fill(128, 0, dy * row);
      return { data: out, width: f.width, height: f.height };
    };
    const moved = frames.map((f, i) => (i >= 2 ? shift(f, 12) : f));
    const results = moved.map((f) => calibrateFrameRings(f.data, f.width, f.height));
    const fused = fuseRingResults(results)!;
    expect(fused.cameraMoved).toBe(true);
    expect(fused.framesUsed).toBeLessThanOrEqual(3);
    const still = fuseRingResults(frames.map((f) => calibrateFrameRings(f.data, f.width, f.height)))!;
    expect(still.cameraMoved).toBe(false);
    // la calibration suit la position finale (décalée de 12 px)
    expect((fused.points.hogCenter.y - still.points.hogCenter.y) * 960).toBeGreaterThan(10);
    expect((fused.points.hogCenter.y - still.points.hogCenter.y) * 960).toBeLessThan(14);
  }, 60000);
});

const lowResPath = sample('kH2LHNt6rzA');
describe.skipIf(!existsSync(lowResPath))('repli sur l\'ancienne méthode (vidéo basse résolution, anneaux pâles)', () => {
  it('se rabat proprement sur la détection historique', () => {
    const frames = [0, 0.5, 1, 1.5, 2].map((t) => decodeFrameAt(lowResPath, t, 204, 360));
    const res = autoCalibrateFromFrames(frames);
    if (res.method === 'legacy') {
      expect(res.confidence).toBeLessThanOrEqual(0.5);
    } else {
      expect(res.confidence).toBeGreaterThan(0.35);
    }
    expect(res.points.backCenter.y).toBeLessThan(res.points.hogCenter.y);
  }, 60000);
});
