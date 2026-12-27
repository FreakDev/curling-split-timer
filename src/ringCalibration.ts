/**
 * Auto-calibration précise par les anneaux de la maison, la hog line et la ligne centrale.
 *
 * Principe (une image de travail d'environ 960 px de grand côté) :
 * 1. masques couleur (bleu, rouge) ;
 * 2. hog line = bande fine et rectiligne, dans n'importe quelle direction de l'image (Hough sur 180°, filtres
 *    de finesse orientés), bordée de glace des deux côtés, centre sous-pixel ;
 * 3. maison = ellipse ajustée de façon robuste sur le bord extérieur de l'anneau de 12 pieds
 *    (tolère un anneau coupé par un joueur, un balai ou le bord de l'image), puis bords sous-pixel des anneaux
 *    12, 8 et 4 pieds ;
 * 4. côté éloigné de la caméra déduit de la perspective (décalage des centres des anneaux concentriques) : la
 *    hog line doit être du côté proche, la back line derrière la maison. Aucune autre hypothèse sur la position
 *    de la caméra (de l'un ou l'autre côté de la piste, plus ou moins oblique) ni sur l'orientation du téléphone ;
 * 5. ligne centrale = crête sombre et fine reliant le bouton à la hog line ;
 * 6. homographie (8 paramètres) ajustée sur des centaines de points contre la géométrie officielle de la piste
 *    (cercles concentriques, hog line, ligne centrale ; jamais la largeur de piste, variable selon les clubs),
 *    avec plusieurs points de départ et une perte robuste aux points aberrants.
 *
 * La sortie reste les 4 repères habituels (back, hog, bords gauche/droit de la maison sur la tee line),
 * en coordonnées normalisées : le chronométrage n'est pas modifié.
 */
import {
  computeHomographyMatrix,
  invertMat3,
  SHEET_CONSTANTS,
  SHEET_WORLD_ANCHORS,
  solveLinearSystem,
  type CalibrationKey,
  type CalibrationPoints,
  type Mat3,
} from './geometry';

const R12 = SHEET_CONSTANTS.HOUSE_RADIUS_M;
const R8 = SHEET_CONSTANTS.EIGHT_FOOT_RADIUS_M;
const R4 = SHEET_CONSTANTS.FOUR_FOOT_RADIUS_M;
const Y_HOG = SHEET_CONSTANTS.Y_HOG_M;
const RINGS = [R12, R8, R4];
const KEYS: CalibrationKey[] = ['backCenter', 'hogCenter', 'houseLeft', 'houseRight'];

/** Grand côté conseillé pour l'image de travail. */
export const RING_CALIBRATION_LONG_SIDE = 960;

export interface RingFrameResult {
  /** Les 4 repères, normalisés (0..1) dans l'image fournie */
  points: CalibrationPoints;
  /** Qualité de l'ajustement (0..1) : résidus faibles et points majoritairement inliers */
  confidence: number;
  /** Distance signée centre de l'image -> hog line, en fraction de la hauteur (détection de mouvement) */
  hogOffset: number;
  /** Angle de la hog line (radians, modulo pi) */
  hogAngle: number;
  /** Ligne centrale trouvée (ajustement le plus contraint) */
  centerLine: boolean;
  /** Famille de marquage de l'anneau de 12 pieds retenu (teinte trouvée dans l'image, ou « sombre ») */
  houseMask: string;
}

// ---------------------------------------------------------------------------------------------
// Outils


/** Générateur pseudo-aléatoire déterministe (résultats reproductibles). */
function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function medianOf(values: ArrayLike<number>): number {
  const a = Array.from(values).sort((p, q) => p - q);
  if (a.length === 0) return NaN;
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : 0.5 * (a[m - 1] + a[m]);
}

function percentileOf(values: ArrayLike<number>, p: number): number {
  const a = Array.from(values).sort((x, y) => x - y);
  if (a.length === 0) return NaN;
  const pos = (p / 100) * (a.length - 1);
  const i = Math.floor(pos);
  const f = pos - i;
  return i + 1 < a.length ? a[i] * (1 - f) + a[i + 1] * f : a[i];
}

interface Pts {
  x: number[];
  y: number[];
}

interface Line {
  dx: number;
  dy: number;
  px: number;
  py: number;
  nx: number;
  ny: number;
}

function sideOf(line: Line, x: number, y: number): number {
  return (x - line.px) * line.nx + (y - line.py) * line.ny;
}

function applyH(m: ArrayLike<number>, x: number, y: number): [number, number] {
  const w = m[6] * x + m[7] * y + m[8];
  return [(m[0] * x + m[1] * y + m[2]) / w, (m[3] * x + m[4] * y + m[5]) / w];
}

// ---------------------------------------------------------------------------------------------
// Image de travail

interface MarkingMask {
  /** Description courte (teinte moyenne ou « sombre ») */
  label: string;
  mask: Uint8Array;
  count: number;
  /** marquage neutre (noir, gris) : bords mesurés sur la luminance, sinon sur la chroma */
  neutral: boolean;
}

interface WorkImage {
  W: number;
  H: number;
  /** Masques candidats de marquages (un par famille de teinte + un pour les marquages sombres/neutres) */
  masks: MarkingMask[];
  /**
   * Canal de contraste lissé servant aux bords sous-pixel (calculé à la demande) :
   * chroma (max - min, toutes teintes confondues) pour un marquage coloré,
   * assombrissement par rapport à la glace locale pour un marquage neutre.
   */
  edgeChannel: (neutral: boolean) => Float32Array;
  gray: Uint8Array;
  /** tout marquage (écart net à la glace), toutes familles confondues */
  marking: Uint8Array;
}

/** Seuil d'écart à la glace (distance RGB) au-delà duquel un pixel est un marquage potentiel. */
const DEV_THRESHOLD = 50;
/** Chroma (max - min) minimal pour qu'un marquage soit classé par teinte. */
const CHROMA_MIN = 35;

/**
 * Prépare l'image de travail sans aucune couleur cible :
 * - la glace est estimée localement (pixels clairs et peu saturés, luminance locale par blocs, teinte globale) ;
 * - un marquage est un pixel qui s'écarte nettement de cette glace (plus sombre et/ou coloré, quelle que soit la teinte) ;
 * - la teinte ne sert qu'à regrouper les pixels d'un même marquage (un anneau partage une teinte),
 *   les pics de teinte étant trouvés dans l'image elle-même ; les marquages neutres (noir, gris) forment leur propre groupe.
 */
function prepareImage(rgba: Uint8ClampedArray, W: number, H: number): WorkImage {
  const n = W * H;
  const luma = new Float32Array(n);
  const chroma = new Uint8Array(n);
  const gray = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const o = i * 4;
    const r = rgba[o];
    const g = rgba[o + 1];
    const b = rgba[o + 2];
    const v = r > g ? (r > b ? r : b) : g > b ? g : b;
    const mn = r < g ? (r < b ? r : b) : g < b ? g : b;
    const l = 0.299 * r + 0.587 * g + 0.114 * b;
    luma[i] = l;
    gray[i] = Math.round(l);
    chroma[i] = v - mn;
  }

  // 1) Luminance locale de la glace : 90e centile des pixels peu chromatiques par bloc, interpolé
  const B = Math.max(16, Math.round(Math.max(W, H) / 30));
  const gw = Math.ceil(W / B);
  const gh = Math.ceil(H / B);
  const grid = new Float32Array(gw * gh).fill(NaN);
  const bhist = new Int32Array(256);
  for (let by = 0; by < gh; by++) {
    for (let bx = 0; bx < gw; bx++) {
      bhist.fill(0);
      let tot = 0;
      let cnt = 0;
      for (let y = by * B; y < Math.min(H, (by + 1) * B); y++) {
        for (let x = bx * B; x < Math.min(W, (bx + 1) * B); x++) {
          tot++;
          const i = y * W + x;
          if (chroma[i] < 40) {
            bhist[gray[i]]++;
            cnt++;
          }
        }
      }
      if (cnt < 0.1 * tot) continue;
      let acc = 0;
      for (let v = 255; v >= 0; v--) {
        acc += bhist[v];
        if (acc >= 0.1 * cnt) {
          grid[by * gw + bx] = v;
          break;
        }
      }
    }
  }
  const valid = Array.from(grid).filter((v) => !Number.isNaN(v));
  const globalIce = valid.length ? percentileOf(valid, 75) : 200;
  // comble les blocs sans glace par la moyenne des voisins (quelques passes), sinon valeur globale
  for (let pass = 0; pass < 4; pass++) {
    const prev = grid.slice();
    for (let by = 0; by < gh; by++) {
      for (let bx = 0; bx < gw; bx++) {
        if (!Number.isNaN(prev[by * gw + bx])) continue;
        let s = 0;
        let c = 0;
        for (let dy = -1; dy <= 1; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            const yy = by + dy;
            const xx = bx + dx;
            if (yy < 0 || xx < 0 || yy >= gh || xx >= gw) continue;
            const v = prev[yy * gw + xx];
            if (!Number.isNaN(v)) {
              s += v;
              c++;
            }
          }
        }
        if (c) grid[by * gw + bx] = s / c;
      }
    }
  }
  for (let k = 0; k < grid.length; k++) if (Number.isNaN(grid[k])) grid[k] = globalIce;
  // interpolation bilinéaire de la grille -> luminance de glace attendue en chaque pixel
  const iceMap = new Float32Array(n);
  for (let y = 0; y < H; y++) {
    const gy = Math.min(gh - 1, Math.max(0, (y + 0.5) / B - 0.5));
    const y0 = Math.floor(gy);
    const y1 = Math.min(gh - 1, y0 + 1);
    const fy = gy - y0;
    for (let x = 0; x < W; x++) {
      const gx = Math.min(gw - 1, Math.max(0, (x + 0.5) / B - 0.5));
      const x0 = Math.floor(gx);
      const x1 = Math.min(gw - 1, x0 + 1);
      const fx = gx - x0;
      iceMap[y * W + x] =
        (grid[y0 * gw + x0] * (1 - fx) + grid[y0 * gw + x1] * fx) * (1 - fy) +
        (grid[y1 * gw + x0] * (1 - fx) + grid[y1 * gw + x1] * fx) * fy;
    }
  }

  // 2) Teinte globale de la glace (rapports r/L, g/L, b/L médians sur la glace claire)
  const tr: number[] = [];
  const tg: number[] = [];
  const tb: number[] = [];
  const step = Math.max(1, Math.floor(n / 40000));
  for (let i = 0; i < n; i += step) {
    if (chroma[i] < 40 && luma[i] > 0.85 * iceMap[i] && luma[i] > 20) {
      const o = i * 4;
      tr.push(rgba[o] / luma[i]);
      tg.push(rgba[o + 1] / luma[i]);
      tb.push(rgba[o + 2] / luma[i]);
    }
  }
  const tint = tr.length > 50 ? [medianOf(tr), medianOf(tg), medianOf(tb)] : [1, 1, 1];

  // 3) Écart à la glace et marquages
  const marking = new Uint8Array(n);
  const hueBin = new Int16Array(n).fill(-1);
  const hist = new Float64Array(36);
  let nMarking = 0;
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      const o = i * 4;
      const L = iceMap[i];
      const dr = rgba[o] - tint[0] * L;
      const dg = rgba[o + 1] - tint[1] * L;
      const db = rgba[o + 2] - tint[2] * L;
      let d = Math.sqrt(dr * dr + dg * dg + db * db);
      // plus clair que la glace et neutre : reflet, pas un marquage
      if (luma[i] > L && chroma[i] < CHROMA_MIN) d = Math.min(d, chroma[i]);
      if (d <= DEV_THRESHOLD) continue;
      marking[i] = 1;
      nMarking++;
      if (chroma[i] >= CHROMA_MIN) {
        const r = rgba[o];
        const g = rgba[o + 1];
        const b = rgba[o + 2];
        const v = Math.max(r, g, b);
        const c = chroma[i];
        let deg: number;
        if (v === r) deg = (60 * (g - b)) / c;
        else if (v === g) deg = 120 + (60 * (b - r)) / c;
        else deg = 240 + (60 * (r - g)) / c;
        if (deg < 0) deg += 360;
        const bin = Math.floor(deg / 10) % 36;
        hueBin[i] = bin;
        hist[bin] += 1;
      }
    }
  }

  // 4) Familles de teinte : pics de l'histogramme circulaire (lissé), propres à cette image
  const smooth = new Float64Array(36);
  for (let k = 0; k < 36; k++) {
    smooth[k] = hist[(k + 35) % 36] + hist[k] + hist[(k + 1) % 36];
  }
  const nChromatic = hist.reduce((acc, v) => acc + v, 0);
  const peaks: number[] = [];
  const order = Array.from({ length: 36 }, (_, k) => k).sort((a, b) => smooth[b] - smooth[a]);
  for (const k of order) {
    if (smooth[k] < Math.max(200, 0.04 * nChromatic) || peaks.length >= 4) break;
    if (smooth[k] < smooth[(k + 35) % 36] || smooth[k] < smooth[(k + 1) % 36]) continue;
    if (peaks.some((p) => Math.min(Math.abs(p - k), 36 - Math.abs(p - k)) < 5)) continue;
    peaks.push(k);
  }
  const masks: MarkingMask[] = peaks.map((p) => ({
    label: `teinte ${p * 10 + 5}°`,
    mask: new Uint8Array(n),
    count: 0,
    neutral: false,
  }));
  const neutral: MarkingMask = { label: 'sombre', mask: new Uint8Array(n), count: 0, neutral: true };
  for (let i = 0; i < n; i++) {
    if (!marking[i]) continue;
    const hb = hueBin[i];
    if (hb < 0) {
      if (luma[i] < iceMap[i]) {
        neutral.mask[i] = 1;
        neutral.count++;
      }
      continue;
    }
    let bestP = -1;
    let bestD = 4; // 35-40° au plus du pic
    for (let k = 0; k < peaks.length; k++) {
      const d = Math.min(Math.abs(peaks[k] - hb), 36 - Math.abs(peaks[k] - hb));
      if (d < bestD) {
        bestD = d;
        bestP = k;
      }
    }
    if (bestP >= 0) {
      masks[bestP].mask[i] = 1;
      masks[bestP].count++;
    }
  }
  if (neutral.count >= 200) masks.push(neutral);

  const dark = new Float32Array(n);
  const chromaF = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    chromaF[i] = chroma[i];
    dark[i] = Math.max(0, iceMap[i] - luma[i]);
  }
  const edgeCache: Array<Float32Array | null> = [null, null];
  return {
    W,
    H,
    masks: masks.filter((m) => m.count >= 200),
    edgeChannel: (neutral: boolean) => {
      const k = neutral ? 1 : 0;
      if (!edgeCache[k]) edgeCache[k] = gaussian3(neutral ? dark : chromaF, W, H);
      return edgeCache[k]!;
    },
    gray,
    marking,
  };
}

/** Flou gaussien 3x3 (sigma 0.7), bords en miroir. */
function gaussian3(src: Float32Array, W: number, H: number): Float32Array {
  const n = W * H;
  const k0 = 0.5811;
  const k1 = 0.20945;
  const tmp = new Float32Array(n);
  for (let y = 0; y < H; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const xl = x > 0 ? x - 1 : 1;
      const xr = x < W - 1 ? x + 1 : W - 2;
      tmp[row + x] = k0 * src[row + x] + k1 * (src[row + xl] + src[row + xr]);
    }
  }
  const out = new Float32Array(n);
  for (let y = 0; y < H; y++) {
    const yu = y > 0 ? y - 1 : 1;
    const yd = y < H - 1 ? y + 1 : H - 2;
    for (let x = 0; x < W; x++) {
      out[y * W + x] = k0 * tmp[y * W + x] + k1 * (tmp[yu * W + x] + tmp[yd * W + x]);
    }
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Composantes connexes (8-connexité)

interface Components {
  n: number;
  labels: Int32Array;
  area: Int32Array;
  x0: Int32Array;
  y0: Int32Array;
  x1: Int32Array;
  y1: Int32Array;
  /** Pixels de la composante k : idx[start[k] .. start[k+1]) */
  start: Int32Array;
  idx: Int32Array;
}

function connectedComponents(mask: Uint8Array, W: number, H: number): Components {
  const labels = new Int32Array(W * H);
  let parent = new Int32Array(1024);
  let next = 1;
  const find = (a: number): number => {
    while (parent[a] !== a) {
      parent[a] = parent[parent[a]];
      a = parent[a];
    }
    return a;
  };
  const union = (a: number, b: number): number => {
    a = find(a);
    b = find(b);
    if (a === b) return a;
    if (a < b) {
      parent[b] = a;
      return a;
    }
    parent[a] = b;
    return b;
  };
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!mask[i]) continue;
      let l = 0;
      const merge = (nl: number) => {
        if (nl === 0) return;
        l = l === 0 ? nl : union(l, nl);
      };
      if (x > 0) merge(labels[i - 1]);
      if (y > 0) {
        if (x > 0) merge(labels[i - W - 1]);
        merge(labels[i - W]);
        if (x < W - 1) merge(labels[i - W + 1]);
      }
      if (l === 0) {
        if (next >= parent.length) {
          const p2 = new Int32Array(parent.length * 2);
          p2.set(parent);
          parent = p2;
        }
        parent[next] = next;
        l = next++;
      }
      labels[i] = l;
    }
  }
  const remap = new Int32Array(next);
  let n = 0;
  for (let k = 1; k < next; k++) {
    const r = find(k);
    if (r === k) remap[k] = ++n;
  }
  for (let k = 1; k < next; k++) remap[k] = remap[find(k)];

  const area = new Int32Array(n + 1);
  const x0 = new Int32Array(n + 1).fill(W);
  const y0 = new Int32Array(n + 1).fill(H);
  const x1 = new Int32Array(n + 1).fill(-1);
  const y1 = new Int32Array(n + 1).fill(-1);
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      if (!labels[i]) continue;
      const l = remap[labels[i]];
      labels[i] = l;
      area[l]++;
      if (x < x0[l]) x0[l] = x;
      if (x > x1[l]) x1[l] = x;
      if (y < y0[l]) y0[l] = y;
      if (y > y1[l]) y1[l] = y;
    }
  }
  const start = new Int32Array(n + 2);
  for (let l = 1; l <= n; l++) start[l + 1] = start[l] + area[l];
  const fill = start.slice();
  const idx = new Int32Array(start[n + 1]);
  for (let i = 0; i < W * H; i++) {
    const l = labels[i];
    if (l) idx[fill[l]++] = i;
  }
  return { n, labels, area, x0, y0, x1, y1, start, idx };
}

// ---------------------------------------------------------------------------------------------
// Droites

/** Ajustement de droite robuste (moindres carrés orthogonaux, poids de Huber). */
function fitLineHuber(xs: ArrayLike<number>, ys: ArrayLike<number>): Line {
  const n = xs.length;
  const w = new Float64Array(n).fill(1);
  let line: Line = { dx: 1, dy: 0, px: 0, py: 0, nx: 0, ny: 1 };
  for (let it = 0; it < 8; it++) {
    let sw = 0;
    let mx = 0;
    let my = 0;
    for (let i = 0; i < n; i++) {
      sw += w[i];
      mx += w[i] * xs[i];
      my += w[i] * ys[i];
    }
    mx /= sw;
    my /= sw;
    let sxx = 0;
    let sxy = 0;
    let syy = 0;
    for (let i = 0; i < n; i++) {
      const ex = xs[i] - mx;
      const ey = ys[i] - my;
      sxx += w[i] * ex * ex;
      sxy += w[i] * ex * ey;
      syy += w[i] * ey * ey;
    }
    const a = 0.5 * Math.atan2(2 * sxy, sxx - syy);
    const dx = Math.cos(a);
    const dy = Math.sin(a);
    line = { dx, dy, px: mx, py: my, nx: -dy, ny: dx };
    for (let i = 0; i < n; i++) {
      const r = Math.abs((xs[i] - mx) * line.nx + (ys[i] - my) * line.ny);
      w[i] = r <= 1.345 ? 1 : 1.345 / r;
    }
  }
  return line;
}

/** Longueur et épaisseur d'un nuage de pixels selon ses axes principaux. */
function principalExtents(xs: ArrayLike<number>, ys: ArrayLike<number>): { L: number; T: number } {
  const n = xs.length;
  let mx = 0;
  let my = 0;
  for (let i = 0; i < n; i++) {
    mx += xs[i];
    my += ys[i];
  }
  mx /= n;
  my /= n;
  let sxx = 0;
  let sxy = 0;
  let syy = 0;
  for (let i = 0; i < n; i++) {
    const ex = xs[i] - mx;
    const ey = ys[i] - my;
    sxx += ex * ex;
    sxy += ex * ey;
    syy += ey * ey;
  }
  const a = 0.5 * Math.atan2(2 * sxy, sxx - syy);
  const c = Math.cos(a);
  const s = Math.sin(a);
  let lmin = Infinity;
  let lmax = -Infinity;
  let tmin = Infinity;
  let tmax = -Infinity;
  for (let i = 0; i < n; i++) {
    const u = xs[i] * c + ys[i] * s;
    const v = -xs[i] * s + ys[i] * c;
    if (u < lmin) lmin = u;
    if (u > lmax) lmax = u;
    if (v < tmin) tmin = v;
    if (v > tmax) tmax = v;
  }
  return { L: lmax - lmin, T: tmax - tmin };
}

interface HogLine {
  line: Line;
  pts: Pts;
  /** longueur du segment détecté (px) */
  score: number;
}

/**
 * Directions de réseau (pas entiers) couvrant 0-180° par pas d'environ 22°, pour les filtres de plage orientés :
 * chaque chaîne de pixels (x + k a, y + k b) partitionne l'image.
 */
const LATTICE_DIRS: Array<[number, number]> = [
  [1, 0],
  [2, 1],
  [1, 1],
  [1, 2],
  [0, 1],
  [-1, 2],
  [-1, 1],
  [-2, 1],
];

/** Direction de réseau la plus proche d'une direction quelconque (au signe près). */
function nearestLatticeDir(dx: number, dy: number): [number, number] {
  let best = LATTICE_DIRS[0];
  let bestC = -1;
  for (const d of LATTICE_DIRS) {
    const c = Math.abs(d[0] * dx + d[1] * dy) / Math.hypot(d[0], d[1]);
    if (c > bestC) {
      bestC = c;
      best = d;
    }
  }
  return best;
}

/**
 * Filtre de finesse orienté : garde les pixels du masque dont la plage continue, le long d'au moins une des
 * directions données, ne dépasse pas maxRun pixels. Une ligne fine (quelle que soit son orientation) reste
 * entière, alors qu'une masse épaisse dans toutes ces directions (joueur, panneau, mur) est écartée.
 */
function thinFilter(mask: Uint8Array, W: number, H: number, maxRun: number, dirs: Array<[number, number]>): Uint8Array {
  const n = W * H;
  const out = new Uint8Array(n);
  const fwd = new Int32Array(n);
  for (const [a, b] of dirs) {
    // longueur de plage = pixels consécutifs du masque avant (fwd) et après (bwd) chaque pixel le long de (a, b) ;
    // toutes les directions ont b > 0 ou (b = 0, a > 0) : le prédécesseur précède en ordre de balayage
    const lim = maxRun / Math.hypot(a, b);
    const off = b * W + a;
    for (let y = 0; y < H; y++) {
      const yp = y - b;
      for (let x = 0; x < W; x++) {
        const i = y * W + x;
        if (!mask[i]) {
          fwd[i] = 0;
          continue;
        }
        const xp = x - a;
        fwd[i] = yp >= 0 && xp >= 0 && xp < W ? fwd[i - off] + 1 : 1;
      }
    }
    // passe arrière : la longueur totale de la plage se propage depuis sa fin
    for (let y = H - 1; y >= 0; y--) {
      const yn = y + b;
      for (let x = W - 1; x >= 0; x--) {
        const i = y * W + x;
        if (!mask[i]) continue;
        const xn = x + a;
        // fwd[i] devient la longueur totale de la plage (valeur du dernier pixel de la plage)
        if (yn < H && xn >= 0 && xn < W && mask[i + off]) fwd[i] = fwd[i + off];
        if (fwd[i] <= lim) out[i] = 1;
      }
    }
  }
  return out;
}

/** Ordonnées extrêmes d'une droite à l'intérieur de l'image (bornes de calcul). */
function lineYRange(line: Line, W: number, H: number): [number, number] {
  const ys: number[] = [];
  if (Math.abs(line.dx) > 1e-9) {
    for (const x of [0, W - 1]) {
      const y = line.py + ((x - line.px) / line.dx) * line.dy;
      if (y >= 0 && y <= H - 1) ys.push(y);
    }
  }
  if (Math.abs(line.dy) > 1e-9) {
    for (const y of [0, H - 1]) {
      const x = line.px + ((y - line.py) / line.dy) * line.dx;
      if (x >= 0 && x <= W - 1) ys.push(y);
    }
  }
  if (ys.length === 0) return [line.py, line.py];
  return [Math.min(...ys), Math.max(...ys)];
}

/**
 * Droites candidates par transformée de Hough sur les pixels fins (toutes directions) :
 * retrouve une ligne même quand elle touche un tapis, un panneau ou du texte de même contraste.
 * Score = longueur du plus long segment continu porté par la droite.
 */
function houghLines(xs: number[], ys: number[], W: number, H: number, maxLines: number): Array<{ score: number; line: Line }> {
  const n = xs.length;
  if (n < 20) return [];
  const minSide = Math.min(W, H);
  const stride = Math.max(1, Math.ceil(n / 20000));
  const NA = 180; // 0..179° par pas de 1° (direction de la droite)
  const RSTEP = 2;
  const rmax = Math.hypot(W, H);
  const NR = Math.ceil((2 * rmax) / RSTEP) + 1;
  const acc = new Int32Array(NA * NR);
  const cs = new Float64Array(NA);
  const sn = new Float64Array(NA);
  for (let a = 0; a < NA; a++) {
    const ang = (a * Math.PI) / 180;
    // normale à la direction (cos ang, sin ang)
    cs[a] = -Math.sin(ang);
    sn[a] = Math.cos(ang);
  }
  for (let k = 0; k < n; k += stride) {
    const x = xs[k];
    const y = ys[k];
    for (let a = 0; a < NA; a++) {
      const r = x * cs[a] + y * sn[a];
      acc[a * NR + Math.round((r + rmax) / RSTEP)]++;
    }
  }
  const minVotes = (0.15 * minSide) / stride;
  const out: Array<{ score: number; line: Line }> = [];
  const used: Array<[number, number]> = [];
  // pics par ordre décroissant de votes (un pic dans le voisinage d'un pic déjà retenu est supprimé)
  const peaks: number[] = [];
  for (let q = 0; q < acc.length; q++) if (acc[q] > minVotes) peaks.push(q);
  peaks.sort((p, q) => acc[q] - acc[p] || p - q);
  let next = 0;
  for (let iter = 0; iter < maxLines * 3 && out.length < maxLines; iter++) {
    let bi = -1;
    while (next < peaks.length) {
      const q = peaks[next++];
      if (acc[q] > 0) {
        bi = q;
        break;
      }
    }
    if (bi < 0) break;
    const a = Math.floor(bi / NR);
    const rb = bi % NR;
    // suppression du voisinage du pic (l'angle est circulaire : direction a + 180° = même droite, r opposé)
    for (let da = -3; da <= 3; da++) {
      for (let dr = -6; dr <= 6; dr++) {
        let aa = a + da;
        let rr = rb + dr;
        if (aa < 0 || aa >= NA) {
          aa = (aa + NA) % NA;
          rr = NR - 1 - rr;
        }
        if (rr >= 0 && rr < NR) acc[aa * NR + rr] = 0;
      }
    }
    const near = ([ua, ur]: [number, number]) => {
      const d = Math.abs(ua - a);
      return d <= 3 ? Math.abs(ur - rb) <= 6 : NA - d <= 3 && Math.abs(NR - 1 - ur - rb) <= 6;
    };
    if (used.some(near)) continue;
    used.push([a, rb]);
    const r = rb * RSTEP - rmax;
    const nx = cs[a];
    const ny = sn[a];
    const dx = ny;
    const dy = -nx;
    // pixels proches de la droite, puis plus long segment continu (trous de moins de 3 % de l'image tolérés)
    const tol = Math.max(3, 0.008 * minSide);
    const ts: number[] = [];
    const ix: number[] = [];
    const iy: number[] = [];
    for (let k = 0; k < n; k++) {
      if (Math.abs(xs[k] * nx + ys[k] * ny - r) < tol) {
        ts.push(xs[k] * dx + ys[k] * dy);
        ix.push(xs[k]);
        iy.push(ys[k]);
      }
    }
    if (ts.length < 20) continue;
    const order = ts.map((_, k) => k).sort((p, q) => ts[p] - ts[q]);
    const gap = 0.03 * Math.max(W, H);
    let bestA = 0;
    let bestB = 0;
    let s0 = 0;
    for (let k = 1; k <= order.length; k++) {
      if (k === order.length || ts[order[k]] - ts[order[k - 1]] > gap) {
        if (ts[order[k - 1]] - ts[order[s0]] > ts[order[bestB]] - ts[order[bestA]]) {
          bestA = s0;
          bestB = k - 1;
        }
        s0 = k;
      }
    }
    const len = ts[order[bestB]] - ts[order[bestA]];
    if (len < 0.2 * minSide) continue;
    const sx: number[] = [];
    const sy: number[] = [];
    for (let k = bestA; k <= bestB; k++) {
      sx.push(ix[order[k]]);
      sy.push(iy[order[k]]);
    }
    out.push({ score: len, line: fitLineHuber(sx, sy) });
  }
  return out;
}

/**
 * Hog lines candidates : structures fines et rectilignes d'une famille de marquages, étendues aux segments
 * colinéaires (la hog line traverse souvent plusieurs pistes). Plusieurs candidates sont rendues :
 * le choix final se fait avec la maison (cohérence géométrique).
 */
function detectHogs(
  fullMask: Uint8Array,
  marking: Uint8Array,
  gray: Uint8Array,
  W: number,
  H: number,
  maxCands = 5,
): HogLine[] {
  // Ne garde que les parties fines (dans au moins une direction) : une ligne, quelle que soit son orientation
  // dans l'image, reste entière, alors qu'une masse épaisse qui la touche (bord de piste, joueur, panneau)
  // en est détachée.
  const maxRun = Math.max(8, Math.round(0.02 * Math.max(W, H)));
  const mask = thinFilter(fullMask, W, H, maxRun, [
    [1, 0],
    [0, 1],
    [1, 1],
    [-1, 1],
  ]);
  const cc = connectedComponents(mask, W, H);
  const minSide = Math.min(W, H);
  const cands: Array<{ score: number; line: Line }> = [];
  // 1) composantes nettes : bande fine et droite isolée
  for (let l = 1; l <= cc.n; l++) {
    if (cc.area[l] < 20) continue;
    const diag = Math.hypot(cc.x1[l] - cc.x0[l], cc.y1[l] - cc.y0[l]);
    if (diag < 0.2 * minSide) continue;
    const xs: number[] = [];
    const ys: number[] = [];
    for (let k = cc.start[l]; k < cc.start[l + 1]; k++) {
      const i = cc.idx[k];
      xs.push(i % W);
      ys.push((i / W) | 0);
    }
    const { L, T } = principalExtents(xs, ys);
    if (L < 0.2 * minSide || L / Math.max(1, T) < 10) continue;
    const line = fitLineHuber(xs, ys);
    const res = xs.map((x, i) => Math.abs(sideOf(line, x, ys[i])));
    if (percentileOf(res, 90) > Math.max(3, 0.012 * minSide)) continue; // pas assez droit
    cands.push({ score: L, line });
  }
  // 2) lignes collées à d'autres marquages : transformée de Hough sur tous les pixels fins
  const allx: number[] = [];
  const ally: number[] = [];
  for (let k = 0; k < cc.idx.length; k++) {
    const i = cc.idx[k];
    allx.push(i % W);
    ally.push((i / W) | 0);
  }
  for (const c of houghLines(allx, ally, W, H, 6)) cands.push(c);
  cands.sort((a, b) => b.score - a.score);

  const scale = Math.max(1, minSide / 540);
  const collect = (line: Line, tol: number): Pts => {
    const out: Pts = { x: [], y: [] };
    for (let k = 0; k < allx.length; k++) {
      if (Math.abs(sideOf(line, allx[k], ally[k])) < tol) {
        out.x.push(allx[k]);
        out.y.push(ally[k]);
      }
    }
    return out;
  };
  const result: HogLine[] = [];
  for (const cand of cands) {
    if (result.length >= maxCands) break;
    let line = cand.line;
    let okLine = true;
    for (const tol of [6, 3]) {
      const sel = collect(line, tol * scale);
      if (sel.x.length < 10) {
        okLine = false;
        break;
      }
      line = fitLineHuber(sel.x, sel.y);
    }
    if (!okLine) continue;
    if (result.some((h) => isSameLine(h.line, line, W, H))) continue;
    // Points centraux sous-pixel : centroïde transversal par colonne (ligne plutôt horizontale dans l'image)
    // ou par rangée (ligne plutôt verticale)
    const sel = collect(line, 3 * scale);
    const byCol = Math.abs(line.dx) >= Math.abs(line.dy);
    const along = byCol ? sel.x : sel.y;
    const across = byCol ? sel.y : sel.x;
    const sum = new Map<number, [number, number]>();
    for (let i = 0; i < along.length; i++) {
      const e = sum.get(along[i]);
      if (e) {
        e[0] += across[i];
        e[1]++;
      } else sum.set(along[i], [across[i], 1]);
    }
    const pts: Pts = { x: [], y: [] };
    for (const [u, [sv, c]] of sum) {
      if (c >= 2) {
        pts.x.push(byCol ? u : sv / c);
        pts.y.push(byCol ? sv / c : u);
      }
    }
    if (pts.x.length < 10) continue;
    // une ligne peinte a de la glace des deux côtés ; le bord d'une grande zone (bande, mur, panneau) non
    if (!iceOnBothSides(line, pts, fullMask, marking, gray, W, H, maxRun)) continue;
    result.push({ line, pts, score: cand.score });
  }
  return result;
}

/**
 * Vrai si la bande détectée est bordée de glace des deux côtés (sur la majorité de sa longueur) : de part et
 * d'autre de la bande, au-delà de son épaisseur locale, l'image ne doit pas être un marquage.
 */
function iceOnBothSides(
  line: Line,
  pts: Pts,
  band: Uint8Array,
  marking: Uint8Array,
  gray: Uint8Array,
  W: number,
  H: number,
  maxRun: number,
): boolean {
  const step = Math.max(1, Math.floor(pts.x.length / 80));
  let n = 0;
  let edge = 0;
  const hit = [0, 0];
  for (let k = 0; k < pts.x.length; k += step) {
    const x0 = pts.x[k];
    const y0 = pts.y[k];
    const ext = [0, 0];
    for (let sgn = 0; sgn < 2; sgn++) {
      const s = sgn ? 1 : -1;
      let t = 1;
      while (t <= maxRun) {
        const x = Math.round(x0 + s * t * line.nx);
        const y = Math.round(y0 + s * t * line.ny);
        if (x < 0 || y < 0 || x >= W || y >= H || !band[y * W + x]) break;
        t++;
      }
      ext[sgn] = t;
    }
    const gap = Math.max(3, 0.5 * (ext[0] + ext[1]));
    let inside = true;
    const mk = [false, false];
    const lum = [0, 0];
    for (let sgn = 0; sgn < 2; sgn++) {
      const s = sgn ? 1 : -1;
      const t = ext[sgn] + gap;
      const x = Math.round(x0 + s * t * line.nx);
      const y = Math.round(y0 + s * t * line.ny);
      if (x < 0 || y < 0 || x >= W || y >= H) {
        inside = false;
        break;
      }
      mk[sgn] = marking[y * W + x] === 1;
      lum[sgn] = gray[y * W + x];
    }
    if (!inside) continue;
    n++;
    if (mk[0]) hit[0]++;
    if (mk[1]) hit[1]++;
    // même fond des deux côtés (glace), pas une frontière entre deux zones de luminance différente
    if (Math.abs(lum[0] - lum[1]) > 40) edge++;
  }
  if (n < 10) return true;
  return hit[0] < 0.6 * n && hit[1] < 0.6 * n && edge < 0.5 * n;
}

function isSameLine(a: Line, b: Line, W: number, H: number): boolean {
  const tol = 4 * Math.max(1, Math.min(W, H) / 540);
  return (
    Math.abs(a.dx * b.dx + a.dy * b.dy) > Math.cos((2 * Math.PI) / 180) &&
    Math.abs(sideOf(a, b.px, b.py)) < tol
  );
}

// ---------------------------------------------------------------------------------------------
// Ellipses

interface Ellipse {
  cx: number;
  cy: number;
  /** demi-grand axe */
  a: number;
  /** demi-petit axe */
  b: number;
  /** angle du grand axe (radians) */
  t: number;
}

function ellRadius(e: Ellipse, x: number, y: number): number {
  const c = Math.cos(e.t);
  const s = Math.sin(e.t);
  const px = x - e.cx;
  const py = y - e.cy;
  const u = px * c + py * s;
  const v = -px * s + py * c;
  return Math.sqrt((u / e.a) ** 2 + (v / e.b) ** 2);
}

function realCubicRoots(a: number, b: number, c: number): number[] {
  // x^3 + a x^2 + b x + c = 0
  const q = (a * a - 3 * b) / 9;
  const r = (2 * a * a * a - 9 * a * b + 27 * c) / 54;
  const q3 = q * q * q;
  if (r * r < q3) {
    const th = Math.acos(Math.max(-1, Math.min(1, r / Math.sqrt(q3))));
    const m = -2 * Math.sqrt(q);
    return [
      m * Math.cos(th / 3) - a / 3,
      m * Math.cos((th + 2 * Math.PI) / 3) - a / 3,
      m * Math.cos((th - 2 * Math.PI) / 3) - a / 3,
    ];
  }
  const A = -Math.sign(r) * Math.cbrt(Math.abs(r) + Math.sqrt(r * r - q3));
  const B = A !== 0 ? q / A : 0;
  return [A + B - a / 3];
}

/** Ajustement direct d'ellipse (Fitzgibbon, forme numériquement stable de Halir & Flusser). */
function fitEllipseDirect(xs: ArrayLike<number>, ys: ArrayLike<number>, sel?: ArrayLike<number>): Ellipse | null {
  const n = sel ? sel.length : xs.length;
  if (n < 6) return null;
  const at = (k: number) => (sel ? sel[k] : k);
  let mx = 0;
  let my = 0;
  for (let k = 0; k < n; k++) {
    mx += xs[at(k)];
    my += ys[at(k)];
  }
  mx /= n;
  my /= n;
  let ss = 0;
  for (let k = 0; k < n; k++) ss += (xs[at(k)] - mx) ** 2 + (ys[at(k)] - my) ** 2;
  const sc = Math.sqrt(ss / n) || 1;
  const S1 = new Float64Array(9);
  const S2 = new Float64Array(9);
  const S3 = new Float64Array(9);
  for (let k = 0; k < n; k++) {
    const u = (xs[at(k)] - mx) / sc;
    const v = (ys[at(k)] - my) / sc;
    const d1 = [u * u, u * v, v * v];
    const d2 = [u, v, 1];
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j < 3; j++) {
        S1[i * 3 + j] += d1[i] * d1[j];
        S2[i * 3 + j] += d1[i] * d2[j];
        S3[i * 3 + j] += d2[i] * d2[j];
      }
    }
  }
  const S3i = invertMat3(Array.from(S3) as Mat3);
  if (!S3i) return null;
  // T = -S3^-1 S2^T
  const T = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += S3i[i * 3 + k] * S2[j * 3 + k];
      T[i * 3 + j] = -s;
    }
  }
  // M = S1 + S2 T, puis M <- C1^-1 M
  const M0 = new Float64Array(9);
  for (let i = 0; i < 3; i++) {
    for (let j = 0; j < 3; j++) {
      let s = S1[i * 3 + j];
      for (let k = 0; k < 3; k++) s += S2[i * 3 + k] * T[k * 3 + j];
      M0[i * 3 + j] = s;
    }
  }
  const M = [
    M0[6] / 2, M0[7] / 2, M0[8] / 2,
    -M0[3], -M0[4], -M0[5],
    M0[0] / 2, M0[1] / 2, M0[2] / 2,
  ];
  const tr = M[0] + M[4] + M[8];
  const minors = M[0] * M[4] - M[1] * M[3] + M[0] * M[8] - M[2] * M[6] + M[4] * M[8] - M[5] * M[7];
  const det =
    M[0] * (M[4] * M[8] - M[5] * M[7]) - M[1] * (M[3] * M[8] - M[5] * M[6]) + M[2] * (M[3] * M[7] - M[4] * M[6]);
  let a1: number[] | null = null;
  for (const lam of realCubicRoots(-tr, minors, -det)) {
    const r0 = [M[0] - lam, M[1], M[2]];
    const r1 = [M[3], M[4] - lam, M[5]];
    const r2 = [M[6], M[7], M[8] - lam];
    const cross = (p: number[], q: number[]) => [
      p[1] * q[2] - p[2] * q[1],
      p[2] * q[0] - p[0] * q[2],
      p[0] * q[1] - p[1] * q[0],
    ];
    let v = cross(r0, r1);
    for (const c of [cross(r0, r2), cross(r1, r2)]) {
      if (Math.hypot(...c) > Math.hypot(...v)) v = c;
    }
    if (4 * v[0] * v[2] - v[1] * v[1] > 0) {
      a1 = v;
      break;
    }
  }
  if (!a1) return null;
  const [A, B, C] = a1;
  const D = T[0] * A + T[1] * B + T[2] * C;
  const E = T[3] * A + T[4] * B + T[5] * C;
  const F = T[6] * A + T[7] * B + T[8] * C;
  const den = B * B - 4 * A * C;
  if (!(den < 0)) return null;
  const x0 = (2 * C * D - B * E) / den;
  const y0 = (2 * A * E - B * D) / den;
  const Fc = A * x0 * x0 + B * x0 * y0 + C * y0 * y0 + D * x0 + E * y0 + F;
  const half = 0.5 * (A + C);
  const dd = Math.sqrt(((A - C) / 2) ** 2 + (B / 2) ** 2);
  const l1 = half - dd;
  const l2 = half + dd;
  const q1 = -Fc / l1;
  const q2 = -Fc / l2;
  if (!(q1 > 0 && q2 > 0)) return null;
  const ax1 = Math.sqrt(q1);
  const ax2 = Math.sqrt(q2);
  // vecteur propre associé à l1
  let vx = B / 2;
  let vy = l1 - A;
  if (Math.hypot(l1 - C, B / 2) > Math.hypot(vx, vy)) {
    vx = l1 - C;
    vy = B / 2;
  }
  let t = Math.atan2(vy, vx);
  let a = ax1;
  let b = ax2;
  if (ax2 > ax1) {
    a = ax2;
    b = ax1;
    t += Math.PI / 2;
  }
  const e: Ellipse = { cx: mx + sc * x0, cy: my + sc * y0, a: a * sc, b: b * sc, t };
  if (![e.cx, e.cy, e.a, e.b, e.t].every(Number.isFinite) || e.b <= 0) return null;
  return e;
}

/** Ajustement d'ellipse robuste et déterministe : rejet itératif des aberrants + tirages RANSAC. */
function fitEllipseRobust(xs: number[], ys: number[], tol: number, seed = 0): { e: Ellipse; inl: Uint8Array } | null {
  const n = xs.length;
  if (n < 6) return null;
  const inliersOf = (e: Ellipse): Uint8Array => {
    const inl = new Uint8Array(n);
    for (let i = 0; i < n; i++) inl[i] = Math.abs(ellRadius(e, xs[i], ys[i]) - 1) < tol ? 1 : 0;
    return inl;
  };
  const count = (inl: Uint8Array) => inl.reduce((s, v) => s + v, 0);
  const cands: Ellipse[] = [];
  let e = fitEllipseDirect(xs, ys);
  if (e) {
    for (let it = 0; it < 6 && e; it++) {
      const dev = new Float64Array(n);
      for (let i = 0; i < n; i++) dev[i] = Math.abs(ellRadius(e, xs[i], ys[i]) - 1);
      const thr = Math.max(tol, 2.5 * medianOf(dev));
      const sel: number[] = [];
      for (let i = 0; i < n; i++) if (dev[i] < thr) sel.push(i);
      if (sel.length < 6) break;
      const e2 = fitEllipseDirect(xs, ys, sel);
      if (!e2) break;
      e = e2;
    }
    cands.push(e);
  }
  const rnd = mulberry32(seed + 1);
  for (let it = 0; it < 60; it++) {
    const pick = new Set<number>();
    while (pick.size < 6) pick.add(Math.floor(rnd() * n));
    const c = fitEllipseDirect(xs, ys, Array.from(pick));
    if (c) cands.push(c);
  }
  let best: Ellipse | null = null;
  let bestInl: Uint8Array | null = null;
  let bestCount = -1;
  for (const c of cands) {
    const inl = inliersOf(c);
    const k = count(inl);
    if (k > bestCount) {
      best = c;
      bestInl = inl;
      bestCount = k;
    }
  }
  if (!best || !bestInl) return null;
  if (bestCount >= 6) {
    const sel: number[] = [];
    for (let i = 0; i < n; i++) if (bestInl[i]) sel.push(i);
    const refit = fitEllipseDirect(xs, ys, sel);
    if (refit) {
      best = refit;
      bestInl = inliersOf(refit);
    }
  }
  return { e: best, inl: bestInl };
}

// ---------------------------------------------------------------------------------------------
// Maison

/** Pixels de bord (au moins un voisin 4-connexe hors du masque), hors des 2 px de bordure d'image. */
function boundaryPixels(inMask: (i: number) => boolean, candidates: Iterable<number>, W: number, H: number): Pts {
  const out: Pts = { x: [], y: [] };
  for (const i of candidates) {
    const x = i % W;
    const y = (i / W) | 0;
    if (x <= 1 || x >= W - 2 || y <= 1 || y >= H - 2) continue;
    if (!inMask(i - 1) || !inMask(i + 1) || !inMask(i - W) || !inMask(i + W)) {
      out.x.push(x);
      out.y.push(y);
    }
  }
  return out;
}

/** Garde, par secteur angulaire, les points les plus extérieurs (anneau coupé en C par un balai ou un joueur). */
function outermost(p: Pts, x0: number, y0: number, w: number, h: number): Pts {
  const cx = x0 + w / 2;
  const cy = y0 + h / 2;
  const hx = Math.max(w, 2) / 2;
  const hy = Math.max(h, 2) / 2;
  const n = p.x.length;
  const r = new Float64Array(n);
  const bin = new Int32Array(n);
  const rmax = new Float64Array(90);
  for (let i = 0; i < n; i++) {
    const qx = (p.x[i] - cx) / hx;
    const qy = (p.y[i] - cy) / hy;
    r[i] = Math.hypot(qx, qy);
    bin[i] = Math.floor(((Math.atan2(qy, qx) + Math.PI) / (2 * Math.PI)) * 90) % 90;
    if (r[i] > rmax[bin[i]]) rmax[bin[i]] = r[i];
  }
  const out: Pts = { x: [], y: [] };
  for (let i = 0; i < n; i++) {
    if (r[i] >= rmax[bin[i]] - 0.04) {
      out.x.push(p.x[i]);
      out.y.push(p.y[i]);
    }
  }
  return out;
}

/** Bords sous-pixel : chaque pixel de bord glisse le long du gradient jusqu'au passage à mi-niveau de l'écart à la glace. */
function subpixelEdges(img: WorkImage, p: Pts, mask: Uint8Array, neutral: boolean): Pts {
  const { W, H } = img;
  const S = img.edgeChannel(neutral);
  // médianes intérieur / extérieur par histogramme (pas de 0.25)
  const hin = new Int32Array(1024);
  const hout = new Int32Array(1024);
  let nin = 0;
  let nout = 0;
  for (let i = 0; i < W * H; i++) {
    const b = Math.min(1023, Math.max(0, Math.round(S[i] * 4)));
    if (mask[i]) {
      hin[b]++;
      nin++;
    } else {
      hout[b]++;
      nout++;
    }
  }
  const histMedian = (h: Int32Array, tot: number) => {
    let acc = 0;
    for (let b = 0; b < h.length; b++) {
      acc += h[b];
      if (acc * 2 >= tot) return b / 4;
    }
    return 0;
  };
  const mid = 0.5 * (histMedian(hin, nin) + histMedian(hout, nout));
  const sample = (x: number, y: number) => {
    if (x < 0 || y < 0 || x > W - 1 || y > H - 1) return 0;
    const xi = Math.min(W - 2, Math.floor(x));
    const yi = Math.min(H - 2, Math.floor(y));
    const fx = x - xi;
    const fy = y - yi;
    const i = yi * W + xi;
    return (
      (S[i] * (1 - fx) + S[i + 1] * fx) * (1 - fy) + (S[i + W] * (1 - fx) + S[i + W + 1] * fx) * fy
    );
  };
  const out: Pts = { x: [], y: [] };
  const NT = 21;
  const prof = new Float64Array(NT);
  for (let k = 0; k < p.x.length; k++) {
    const x = p.x[k];
    const y = p.y[k];
    const i = y * W + x;
    const gx = S[i - W + 1] + 2 * S[i + 1] + S[i + W + 1] - S[i - W - 1] - 2 * S[i - 1] - S[i + W - 1];
    const gy = S[i + W - 1] + 2 * S[i + W] + S[i + W + 1] - S[i - W - 1] - 2 * S[i - W] - S[i - W + 1];
    const gn = Math.hypot(gx, gy);
    if (gn <= 1e-3) continue;
    const nx = gx / gn;
    const ny = gy / gn;
    for (let j = 0; j < NT; j++) {
      const t = -2.5 + 0.25 * j;
      prof[j] = sample(x + t * nx, y + t * ny) - mid;
    }
    let bestJ = -1;
    for (let j = 0; j < NT - 1; j++) {
      if (prof[j] < 0 && prof[j + 1] >= 0) {
        if (bestJ < 0 || Math.abs(-2.5 + 0.25 * j) < Math.abs(-2.5 + 0.25 * bestJ)) bestJ = j;
      }
    }
    if (bestJ < 0) continue;
    const t = -2.5 + 0.25 * bestJ + ((0 - prof[bestJ]) / (prof[bestJ + 1] - prof[bestJ])) * 0.25;
    out.x.push(x + t * nx);
    out.y.push(y + t * ny);
  }
  return out;
}

interface RingGroup {
  R: number;
  pts: Pts;
}

interface HouseFit {
  e12: Ellipse;
  groups: RingGroup[];
  allc: Pts;
}

interface HouseCandidate {
  e12: Ellipse;
  /** fraction d'inliers du contour extérieur et couverture angulaire (qualité géométrique) */
  frac: number;
  angCov: number;
  /** nombre de pixels de bord proches des anneaux 12/8/4 pieds (avant affinage sous-pixel) */
  nRing: number;
  /** affinage sous-pixel des bords (coûteux : seulement pour le candidat retenu) */
  refine: () => HouseFit;
  /** indice de perspective : côté de la maison éloigné de la caméra (repère normalisé), si mesurable */
  far: { z: [number, number]; n: number } | null;
}

/**
 * Indice de perspective, sans hypothèse d'orientation : sous perspective, le centre de l'ellipse image d'un cercle
 * est décalé vers la caméra d'autant plus que le cercle est grand (décalage relatif ~ R / distance). Le centre
 * des anneaux intérieurs (8 et 4 pieds) est donc décalé, par rapport à celui de l'anneau de 12 pieds, vers le
 * côté éloigné de la maison. Retourne ce décalage (repère normalisé de l'anneau de 12 pieds, ramené à un
 * décalage par unité de (1 - k²)), soit environ (R / distance) x direction « loin ».
 */
function farDirection(e12: Ellipse, p: Pts): { z: [number, number]; n: number } | null {
  const { major, minor } = ellipseFrame(e12);
  const det = major[0] * minor[1] - major[1] * minor[0];
  if (Math.abs(det) < 1e-9) return null;
  const toNorm = (dx: number, dy: number): [number, number] => [
    (dx * minor[1] - dy * minor[0]) / det,
    (major[0] * dy - major[1] * dx) / det,
  ];
  const fitBand = (lo: number, hi: number, k: number): Ellipse | null => {
    const xs: number[] = [];
    const ys: number[] = [];
    for (let i = 0; i < p.x.length; i++) {
      const r = ellRadius(e12, p.x[i], p.y[i]);
      if (r >= lo && r <= hi) {
        xs.push(p.x[i]);
        ys.push(p.y[i]);
      }
    }
    if (xs.length < 30) return null;
    const f = fitEllipseRobust(xs, ys, 0.04, 7);
    if (!f) return null;
    let nin = 0;
    for (let i = 0; i < f.inl.length; i++) nin += f.inl[i];
    if (nin < 25 || nin < 0.5 * xs.length) return null;
    const ra = f.e.a / e12.a;
    const rb = f.e.b / e12.b;
    if (ra < 0.8 * k || ra > 1.25 * k || rb < 0.7 * k || rb > 1.4 * k) return null;
    return f.e;
  };
  // centres des anneaux de rayon relatif k : c(k) = c0 + k² v (v : vers la caméra) ; estimations par paires
  const rings: Array<{ k: number; e: Ellipse }> = [];
  for (const [lo, hi, k] of [
    [0.88, 1.12, 1],
    [0.5, 0.85, R8 / R12],
    [0.15, 0.5, R4 / R12],
  ]) {
    const e = fitBand(lo, hi, k);
    if (e) rings.push({ k, e });
  }
  const est: Array<[number, number]> = [];
  for (let i = 0; i < rings.length; i++) {
    for (let j = i + 1; j < rings.length; j++) {
      const g = rings[i].k ** 2 - rings[j].k ** 2;
      const z = toNorm(rings[j].e.cx - rings[i].e.cx, rings[j].e.cy - rings[i].e.cy);
      est.push([z[0] / g, z[1] / g]);
    }
  }
  if (est.length === 0) return null;
  // estimations discordantes (anneau masqué par un joueur, mal ajusté) : pas d'indice fiable
  for (let i = 0; i < est.length; i++) {
    for (let j = i + 1; j < est.length; j++) {
      const ni = Math.hypot(est[i][0], est[i][1]);
      const nj = Math.hypot(est[j][0], est[j][1]);
      if (est[i][0] * est[j][0] + est[i][1] * est[j][1] < 0.5 * ni * nj) return null;
    }
  }
  // moyenne pondérée : les paires impliquant l'anneau de 12 pieds (plus grand écart) d'abord
  let zx = 0;
  let zy = 0;
  for (const e of est) {
    zx += e[0];
    zy += e[1];
  }
  return { z: [zx / est.length, zy / est.length], n: rings.length - 1 };
}

/**
 * Maisons candidates d'une famille de marquages : ellipses nettes ajustées sur le bord extérieur des composantes
 * (indépendamment de la hog line ; la cohérence avec elle est vérifiée ensuite).
 */
function detectHouses(img: WorkImage, mk: MarkingMask, maxCands = 4, runDir?: [number, number]): HouseCandidate[] {
  const m = mk.mask;
  const { W, H } = img;
  // Marquages neutres : on détache l'anneau des grandes masses sombres (murs, joueurs, tapis), allongées
  // perpendiculairement à la glace : plages mesurées le long de la normale de la hog line candidate
  let mc = m;
  if (mk.neutral) {
    mc = thinFilter(m, W, H, Math.round(0.06 * Math.max(W, H)), [runDir ?? [0, 1]]);
  }
  const cc = connectedComponents(mc, W, H);
  if (cc.n === 0) return [];
  const order = Array.from({ length: cc.n }, (_, k) => k + 1)
    .sort((p, q) => cc.area[q] - cc.area[p])
    .slice(0, 12);
  const found: Array<{ score: number; e: Ellipse; frac: number; angCov: number }> = [];
  for (const l of order) {
    if (cc.area[l] < 0.0005 * W * H) continue;
    const labels = cc.labels;
    const range = cc.idx.subarray(cc.start[l], cc.start[l + 1]);
    let outer = boundaryPixels((i) => labels[i] === l, range, W, H);
    outer = outermost(outer, cc.x0[l], cc.y0[l], cc.x1[l] - cc.x0[l] + 1, cc.y1[l] - cc.y0[l] + 1);
    if (outer.x.length > 600) {
      const st = outer.x.length / 600;
      const sub: Pts = { x: [], y: [] };
      for (let k = 0; k < outer.x.length; k += st) {
        sub.x.push(outer.x[Math.floor(k)]);
        sub.y.push(outer.y[Math.floor(k)]);
      }
      outer = sub;
    }
    const fit = fitEllipseRobust(outer.x, outer.y, 0.05);
    if (!fit) continue;
    const { e, inl } = fit;
    // ellipse ni dégénérée ni presque ronde (vue oblique), de taille compatible avec l'image (maison partielle admise)
    if (!(e.b / e.a > 0.06 && e.b / e.a < 0.9) || 2 * e.a > 2 * Math.max(W, H)) continue;
    let nin = 0;
    const bins = new Set<number>();
    for (let i = 0; i < inl.length; i++) {
      if (!inl[i]) continue;
      nin++;
      const deg = (Math.atan2(outer.y[i] - e.cy, outer.x[i] - e.cx) * 180) / Math.PI;
      bins.add(Math.round(deg / 15));
    }
    const frac = nin / inl.length;
    const angCov = bins.size / 24;
    if (angCov < 0.35) continue; // le contour doit faire le tour de l'ellipse (pas une bande droite)
    // Plusieurs maisons visibles : on privilégie la plus grande et la plus proche du centre de l'image
    // (la qualité géométrique prime : une masse sombre quelconque peut être plus grande que l'anneau)
    const score = cc.area[l] * frac ** 3 * angCov ** 2 * (1 - 0.3 * Math.min(0.5, Math.hypot(e.cx / W - 0.5, e.cy / H - 0.5)));
    // anneau de 4 pieds pris pour la maison (anneau de 12 pieds coupé par un joueur) : entouré d'un anneau de
    // glace (8 pieds) puis de la bande de 12 pieds de même couleur, entre 2 et 3 fois son rayon -> la maison est
    // l'ellipse 3 fois plus grande (marquages colorés seulement : les marquages sombres incluent tout le décor)
    const fourFoot =
      !mk.neutral && annulusCoverage(m, W, H, e, 1.25, 1.75) < 0.25 && annulusCoverage(m, W, H, e, 2.15, 2.85) > 0.5;
    const e12 = fourFoot ? { ...e, a: e.a * (R12 / R4), b: e.b * (R12 / R4) } : e;
    found.push({ score, e: e12, frac, angCov });
  }
  found.sort((p, q) => q.score - p.score);
  return found.slice(0, maxCands).map(({ e, frac, angCov }) => houseCandidate(img, mk, m, e, frac, angCov));
}

/** Fraction (parmi les points dans l'image) d'un anneau elliptique concentrique [r0, r1] couverte par le masque. */
function annulusCoverage(m: Uint8Array, W: number, H: number, e: Ellipse, r0: number, r1: number): number {
  const c = Math.cos(e.t);
  const s = Math.sin(e.t);
  let n = 0;
  let hit = 0;
  for (let k = 0; k < 72; k++) {
    const th = (k * Math.PI) / 36;
    for (const r of [r0, 0.5 * (r0 + r1), r1]) {
      const u = r * e.a * Math.cos(th);
      const v = r * e.b * Math.sin(th);
      const x = Math.round(e.cx + u * c - v * s);
      const y = Math.round(e.cy + u * s + v * c);
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      n++;
      if (m[y * W + x]) hit++;
    }
  }
  return n >= 30 ? hit / n : 0;
}

function houseCandidate(
  img: WorkImage,
  mk: MarkingMask,
  m: Uint8Array,
  e12: Ellipse,
  frac: number,
  angCov: number,
): HouseCandidate {
  const { W, H } = img;
  // Tous les bords (extérieurs et intérieurs) dans la zone de l'ellipse élargie
  const roi: Ellipse = { ...e12, a: e12.a * 1.3, b: e12.b * 1.15 };
  const inRoi = new Uint8Array(W * H);
  const cand: number[] = [];
  const x0 = Math.max(0, Math.floor(roi.cx - roi.a - 1));
  const x1 = Math.min(W - 1, Math.ceil(roi.cx + roi.a + 1));
  const y0 = Math.max(0, Math.floor(roi.cy - roi.a - 1));
  const y1 = Math.min(H - 1, Math.ceil(roi.cy + roi.a + 1));
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const i = y * W + x;
      if (m[i] && ellRadius(roi, x, y) <= 1) {
        inRoi[i] = 1;
        cand.push(i);
      }
    }
  }
  const raw = boundaryPixels((i) => inRoi[i] === 1, cand, W, H);
  const group = (allc: Pts): RingGroup[] => {
    const groups: RingGroup[] = RINGS.map((R) => ({ R, pts: { x: [], y: [] } }));
    for (let i = 0; i < allc.x.length; i++) {
      const r = ellRadius(e12, allc.x[i], allc.y[i]);
      for (const g of groups) {
        if (Math.abs(r - g.R / R12) < 0.09) {
          g.pts.x.push(allc.x[i]);
          g.pts.y.push(allc.y[i]);
        }
      }
    }
    return groups;
  };
  const nRing = group(raw).reduce((acc, g) => acc + g.pts.x.length, 0);
  return {
    e12,
    frac,
    angCov,
    nRing,
    far: farDirection(e12, raw),
    refine: () => {
      const allc = subpixelEdges(img, raw, m, mk.neutral);
      return { e12, groups: group(allc), allc };
    },
  };
}

// ---------------------------------------------------------------------------------------------
// Ligne centrale

/** Extremum glissant horizontal (demi-largeur hw), max si sign = 1, min si sign = -1 (via négation). */
function rowExtremum(src: Uint8Array, W: number, y0: number, y1: number, hw: number, isMax: boolean, out: Uint8Array): void {
  for (let y = y0; y < y1; y++) {
    const row = y * W;
    for (let x = 0; x < W; x++) {
      const xa = x - hw < 0 ? 0 : x - hw;
      const xb = x + hw >= W ? W - 1 : x + hw;
      let v = src[row + xa];
      if (isMax) {
        for (let xx = xa + 1; xx <= xb; xx++) if (src[row + xx] > v) v = src[row + xx];
      } else {
        for (let xx = xa + 1; xx <= xb; xx++) if (src[row + xx] < v) v = src[row + xx];
      }
      out[row + x] = v;
    }
  }
}

/**
 * Carte « black-hat » (fermeture - image) : fines structures plus sombres que leur voisinage.
 * Calculée seulement sur les lignes y0..y1 (zone entre la maison et la hog line).
 */
function blackHat(gray: Uint8Array, W: number, H: number, y0: number, y1: number): Uint8Array {
  const k = Math.max(5, Math.round(Math.min(W, H) / 110) | 1);
  const r = k >> 1;
  // élément structurant elliptique (même construction qu'OpenCV) : demi-largeur par ligne
  const spanHw: number[] = [];
  for (let dy = -r; dy <= r; dy++) {
    spanHw.push(Math.round(r * Math.sqrt(Math.max(0, (r * r - dy * dy) / (r * r)))));
  }
  const widths = Array.from(new Set(spanHw));
  const rowBuf = widths.map(() => new Uint8Array(W * H));
  const rows = spanHw.map((hw) => rowBuf[widths.indexOf(hw)]);
  const morph = (src: Uint8Array, isMax: boolean, out: Uint8Array, ya: number, yb: number) => {
    const ra = Math.max(0, ya - r);
    const rb = Math.min(H, yb + r);
    for (let w = 0; w < widths.length; w++) rowExtremum(src, W, ra, rb, widths[w], isMax, rowBuf[w]);
    for (let y = ya; y < yb; y++) {
      const da = Math.max(0, r - y);
      const db = Math.min(rows.length - 1, H - 1 - y + r);
      for (let x = 0; x < W; x++) {
        let v = isMax ? 0 : 255;
        for (let d = da; d <= db; d++) {
          const t = rows[d][(y + d - r) * W + x];
          if (isMax) {
            if (t > v) v = t;
          } else if (t < v) v = t;
        }
        out[y * W + x] = v;
      }
    }
  };
  const ya = Math.max(0, Math.floor(y0));
  const yb = Math.min(H, Math.ceil(y1));
  const dil = new Uint8Array(W * H);
  morph(gray, true, dil, Math.max(0, ya - r), Math.min(H, yb + r));
  const out = new Uint8Array(W * H);
  morph(dil, false, out, ya, yb);
  for (let y = ya; y < yb; y++) {
    for (let x = 0; x < W; x++) {
      const i = y * W + x;
      out[i] = out[i] > gray[i] ? out[i] - gray[i] : 0;
    }
  }
  return out;
}

function ransacLine(p: Pts, tol: number, seed = 1): Pts | null {
  const n = p.x.length;
  if (n < 25) return null;
  const rnd = mulberry32(seed);
  let best: Uint8Array | null = null;
  let bestCount = 0;
  for (let it = 0; it < 200; it++) {
    const i = Math.floor(rnd() * n);
    let j = Math.floor(rnd() * (n - 1));
    if (j >= i) j++;
    const dx = p.x[j] - p.x[i];
    const dy = p.y[j] - p.y[i];
    const L = Math.hypot(dx, dy);
    if (L < 5) continue;
    const nx = -dy / L;
    const ny = dx / L;
    const inl = new Uint8Array(n);
    let c = 0;
    for (let k = 0; k < n; k++) {
      if (Math.abs((p.x[k] - p.x[i]) * nx + (p.y[k] - p.y[i]) * ny) < tol) {
        inl[k] = 1;
        c++;
      }
    }
    if (c > bestCount) {
      best = inl;
      bestCount = c;
    }
  }
  if (!best || bestCount < Math.max(25, 0.5 * n)) return null;
  const out: Pts = { x: [], y: [] };
  for (let k = 0; k < n; k++) {
    if (best[k]) {
      out.x.push(p.x[k]);
      out.y.push(p.y[k]);
    }
  }
  return out;
}

/** Ligne sombre fine reliant le centre de la maison à la hog line (recherche exhaustive du croisement). */
function detectCenterLine(
  bh: Uint8Array,
  W: number,
  H: number,
  e12: Ellipse,
  hog: HogLine,
  sc: number,
): { pts: Pts; cross: [number, number] } | null {
  const bx = e12.cx;
  const by = e12.cy;
  const { dx: hdx, dy: hdy, px: hpx, py: hpy } = hog.line;
  const tf = (bx - hpx) * hdx + (by - hpy) * hdy;
  const fx = hpx + tf * hdx;
  const fy = hpy + tf * hdy;
  const NU = 80;
  const scores: number[] = [];
  const crosses: Array<[number, number]> = [];
  const span = 2 * Math.max(W, H);
  for (let t = -span; t < span; t += 1) {
    const cx = fx + t * hdx;
    const cy = fy + t * hdy;
    const dx = cx - bx;
    const dy = cy - by;
    const L = Math.hypot(dx, dy);
    if (L < 0.05 * Math.max(W, H)) continue;
    const nx = -dy / L;
    const ny = dx / L;
    let ok = 0;
    let hits = 0;
    for (let k = 0; k < NU; k++) {
      const u = 0.3 + (0.67 * k) / (NU - 1);
      const px = bx + u * dx;
      const py = by + u * dy;
      if (px < 2 || px >= W - 2 || py < 2 || py >= H - 2) continue;
      ok++;
      let v = 0;
      for (let o = -1; o <= 1; o++) {
        const qx = Math.round(px + o * nx);
        const qy = Math.round(py + o * ny);
        const s = bh[qy * W + qx];
        if (s > v) v = s;
      }
      if (v > 8) hits++;
    }
    if (ok < 30) continue;
    scores.push(hits / ok);
    crosses.push([cx, cy]);
  }
  if (scores.length === 0) return null;
  let bi = 0;
  for (let i = 1; i < scores.length; i++) if (scores[i] > scores[bi]) bi = i;
  if (scores[bi] < 0.35 || scores[bi] - medianOf(scores) < 0.15) return null;
  const [cx, cy] = crosses[bi];
  const dx = cx - bx;
  const dy = cy - by;
  const L = Math.hypot(dx, dy);
  const nx = -dy / L;
  const ny = dx / L;
  const band = Math.max(2, Math.floor(2 * sc));
  const raw: Pts = { x: [], y: [] };
  const nSteps = Math.floor(L);
  const prof = new Float64Array(2 * band + 1);
  for (let k = 0; k < nSteps; k++) {
    const u = 0.3 + (0.67 * k) / Math.max(1, nSteps - 1);
    const px = bx + u * dx;
    const py = by + u * dy;
    let inside = true;
    for (let o = -band; o <= band; o++) {
      const qx = Math.round(px + o * nx);
      const qy = Math.round(py + o * ny);
      if (qx < 0 || qy < 0 || qx >= W || qy >= H) {
        inside = false;
        break;
      }
      prof[o + band] = bh[qy * W + qx];
    }
    if (!inside) continue;
    let j = 0;
    for (let q = 1; q < prof.length; q++) if (prof[q] > prof[j]) j = q;
    if (prof[j] < 8 || j === 0 || j === prof.length - 1) continue;
    const den = prof[j - 1] - 2 * prof[j] + prof[j + 1];
    const sub = den !== 0 ? (0.5 * (prof[j - 1] - prof[j + 1])) / den : 0;
    const o = j - band + sub;
    raw.x.push(px + o * nx);
    raw.y.push(py + o * ny);
  }
  const pts = ransacLine(raw, 0.7 * sc);
  if (!pts) return null;
  return { pts, cross: [cx, cy] };
}

// ---------------------------------------------------------------------------------------------
// Ajustement de l'homographie

interface Feature {
  xs: Float64Array;
  ys: Float64Array;
  /** 'ring' : point sur le cercle de rayon R ; 'line' : coordonnée glace [axis] = val */
  ring: boolean;
  R: number;
  axis: 0 | 1;
  val: number;
  name: string;
  /** poids de chaque résidu (poids de la famille / racine du nombre de points) */
  f: number;
}

function makeFeature(p: Pts, opts: Omit<Feature, 'xs' | 'ys' | 'f'>, maxPts: number, wt = 1): Feature {
  const n = p.x.length;
  const stride = Math.max(1, n / maxPts);
  const xs: number[] = [];
  const ys: number[] = [];
  for (let k = 0; k < n; k += stride) {
    const i = Math.floor(k);
    xs.push(p.x[i]);
    ys.push(p.y[i]);
  }
  // le poids reste celui de la famille complète (sous-échantillonnage neutre)
  return { ...opts, xs: Float64Array.from(xs), ys: Float64Array.from(ys), f: wt / Math.sqrt(xs.length) };
}

class HomographyFitter {
  groups: RingGroup[];
  hog: Pts;
  lines: Array<{ pts: Pts; axis: 0 | 1; val: number; name: string }> = [];
  constructor(
    groups: RingGroup[],
    hog: Pts,
    private readonly fScale: number,
  ) {
    this.groups = groups.filter((g) => g.pts.x.length >= 8);
    this.hog = hog;
  }

  features(maxPts: number): Feature[] {
    const out: Feature[] = this.groups.map((g) =>
      makeFeature(g.pts, { ring: true, R: g.R, axis: 0, val: 0, name: `ring${g.R.toFixed(2)}` }, maxPts),
    );
    out.push(makeFeature(this.hog, { ring: false, R: 0, axis: 1, val: Y_HOG, name: 'hog' }, maxPts));
    for (const l of this.lines) {
      out.push(makeFeature(l.pts, { ring: false, R: 0, axis: l.axis, val: l.val, name: l.name }, maxPts));
    }
    return out;
  }

  /** Réaffecte tous les points de bord à l'anneau modèle le plus proche (rejet au-delà de gate px). */
  reassign(Hm: Mat3, gate: number, allc: Pts): void {
    const Hi = invertMat3(Hm);
    if (!Hi) return;
    const groups: RingGroup[] = RINGS.map((R) => ({ R, pts: { x: [], y: [] } }));
    for (let i = 0; i < allc.x.length; i++) {
      const px = allc.x[i];
      const py = allc.y[i];
      const [wx, wy] = applyH(Hi, px, py);
      const rad = Math.hypot(wx, wy) + 1e-9;
      let bestK = -1;
      let bestE = Infinity;
      for (let k = 0; k < RINGS.length; k++) {
        const [qx, qy] = applyH(Hm, (wx / rad) * RINGS[k], (wy / rad) * RINGS[k]);
        const e = Math.hypot(px - qx, py - qy);
        if (e < bestE) {
          bestE = e;
          bestK = k;
        }
      }
      if (bestE < gate) {
        groups[bestK].pts.x.push(px);
        groups[bestK].pts.y.push(py);
      }
    }
    this.groups = groups.filter((g) => g.pts.x.length >= 8);
  }

  static residuals(feats: Feature[], x: ArrayLike<number>, out: Float64Array): boolean {
    const Hm: Mat3 = [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1];
    const Hi = invertMat3(Hm);
    if (!Hi) return false;
    let k = 0;
    for (const ft of feats) {
      const { xs, ys, f } = ft;
      for (let i = 0; i < xs.length; i++) {
        const px = xs[i];
        const py = ys[i];
        const iw = Hi[6] * px + Hi[7] * py + Hi[8];
        let wx = (Hi[0] * px + Hi[1] * py + Hi[2]) / iw;
        let wy = (Hi[3] * px + Hi[4] * py + Hi[5]) / iw;
        if (ft.ring) {
          const rad = Math.hypot(wx, wy) + 1e-9;
          wx = (wx / rad) * ft.R;
          wy = (wy / rad) * ft.R;
        } else if (ft.axis === 0) wx = ft.val;
        else wy = ft.val;
        const w = Hm[6] * wx + Hm[7] * wy + 1;
        let ex = (px - (Hm[0] * wx + Hm[1] * wy + Hm[2]) / w) * f;
        let ey = (py - (Hm[3] * wx + Hm[4] * wy + Hm[5]) / w) * f;
        if (!Number.isFinite(ex)) ex = 1e3;
        if (!Number.isFinite(ey)) ey = 1e3;
        out[k++] = ex;
        out[k++] = ey;
      }
    }
    return true;
  }

  /** Levenberg-Marquardt, perte robuste « soft L1 » (moindres carrés repondérés), jacobien numérique. */
  fit(H0: Mat3, maxIter: number, maxPts = 300): { H: Mat3; cost: number } {
    const feats = this.features(maxPts);
    const m = 2 * feats.reduce((s, f) => s + f.xs.length, 0);
    const fs2 = this.fScale * this.fScale;
    const robustCost = (r: Float64Array) => {
      let c = 0;
      for (let i = 0; i < m; i++) c += 2 * (Math.sqrt(1 + (r[i] * r[i]) / fs2) - 1);
      return c * fs2;
    };
    const x = new Float64Array(8);
    for (let j = 0; j < 8; j++) x[j] = H0[j] / H0[8];
    let r = new Float64Array(m);
    if (!HomographyFitter.residuals(feats, x, r)) return { H: H0, cost: Infinity };
    let cost = robustCost(r);
    let lambda = 1e-3;
    const J = new Float64Array(m * 8);
    const rj = new Float64Array(m);
    const xn = new Float64Array(8);
    let rn = new Float64Array(m);
    for (let it = 0; it < maxIter; it++) {
      for (let j = 0; j < 8; j++) {
        const h = 1e-6 * Math.max(Math.abs(x[j]), 1e-3);
        const keep = x[j];
        x[j] = keep + h;
        HomographyFitter.residuals(feats, x, rj);
        x[j] = keep;
        for (let i = 0; i < m; i++) J[i * 8 + j] = (rj[i] - r[i]) / h;
      }
      const A: number[][] = Array.from({ length: 8 }, () => new Array(8).fill(0));
      const g = new Array(8).fill(0);
      for (let i = 0; i < m; i++) {
        const w = 1 / Math.sqrt(1 + (r[i] * r[i]) / fs2);
        const row = i * 8;
        for (let a = 0; a < 8; a++) {
          const ja = J[row + a] * w;
          if (ja === 0) continue;
          g[a] += ja * r[i];
          for (let b = a; b < 8; b++) A[a][b] += ja * J[row + b];
        }
      }
      for (let a = 0; a < 8; a++) for (let b = 0; b < a; b++) A[a][b] = A[b][a];
      let improved = false;
      while (lambda < 1e10) {
        const Ad = A.map((row, a) => row.map((v, b) => (a === b ? v + lambda * Math.max(v, 1e-12) : v)));
        const step = solveLinearSystem(Ad, g.map((v) => -v));
        if (!step) {
          lambda *= 4;
          continue;
        }
        for (let j = 0; j < 8; j++) xn[j] = x[j] + step[j];
        if (HomographyFitter.residuals(feats, xn, rn)) {
          const cn = robustCost(rn);
          if (cn < cost) {
            const rel = (cost - cn) / Math.max(cost, 1e-12);
            x.set(xn);
            const tmp = r;
            r = rn;
            rn = tmp;
            cost = cn;
            lambda = Math.max(lambda / 3, 1e-9);
            improved = rel > 1e-8;
            break;
          }
        }
        lambda *= 4;
      }
      if (!improved) break;
    }
    return { H: [x[0], x[1], x[2], x[3], x[4], x[5], x[6], x[7], 1], cost };
  }

  /** Erreurs par famille de points (px), pour la confiance. */
  stats(Hm: Mat3, sc: number): { med: number; inl: number } {
    const feats = this.features(Infinity);
    const meds: number[] = [];
    const fracs: number[] = [];
    for (const ft of feats) {
      const r = new Float64Array(2 * ft.xs.length);
      HomographyFitter.residuals([{ ...ft, f: 1 }], Hm, r);
      const e: number[] = [];
      for (let i = 0; i < ft.xs.length; i++) e.push(Math.hypot(r[2 * i], r[2 * i + 1]));
      meds.push(medianOf(e));
      fracs.push(e.filter((v) => v < 1.5 * sc).length / Math.max(1, e.length));
    }
    return { med: medianOf(meds) / sc, inl: fracs.reduce((s, v) => s + v, 0) / Math.max(1, fracs.length) };
  }
}

function ellipseFrame(e: Ellipse) {
  const c = Math.cos(e.t);
  const s = Math.sin(e.t);
  return {
    c: [e.cx, e.cy] as [number, number],
    major: [c * e.a, s * e.a] as [number, number],
    minor: [-s * e.b, c * e.b] as [number, number],
  };
}

/**
 * Repère normalisé de l'ellipse (cercle unité, approximation affine de la maison) et position de la hog line
 * dans ce repère : unit = direction (unitaire) du centre vers la ligne, dist = distance en rayons.
 * Aucune hypothèse sur l'orientation de l'image : l'axe de la piste est la direction conjuguée de la hog line.
 */
function hogInEllipseFrame(e: Ellipse, line: Line) {
  const { c, major, minor } = ellipseFrame(e);
  // point z du cercle unité -> image : c + z0 * major + z1 * minor
  const toImg = (z0: number, z1: number) => ({ x: c[0] + z0 * major[0] + z1 * minor[0], y: c[1] + z0 * major[1] + z1 * minor[1] });
  // droite n . (x - p) = 0  ->  (M^T n) . z = n . (p - c)
  const m0 = major[0] * line.nx + major[1] * line.ny;
  const m1 = minor[0] * line.nx + minor[1] * line.ny;
  const mn = Math.hypot(m0, m1) || 1e-12;
  const off = (line.nx * (line.px - c[0]) + line.ny * (line.py - c[1])) / mn;
  const sg = off >= 0 ? 1 : -1;
  return { toImg, unit: [(sg * m0) / mn, (sg * m1) / mn] as [number, number], dist: Math.abs(off) };
}

/**
 * Homographies de départ. Back = bord de la maison opposé à la hog line le long de l'axe de la piste
 * (seule hypothèse : la back line est derrière la maison vue depuis la hog line), bords de la tee line =
 * diamètre conjugué. Centre de la hog line : pied de la perpendiculaire (repère normalisé), ou croisement
 * avec la ligne centrale, plus un balayage le long de la ligne.
 */
function initCandidates(house: HouseFit, hog: HogLine, W: number, H: number, cross?: [number, number]): Mat3[] {
  const { toImg, unit, dist } = hogInEllipseFrame(house.e12, hog.line);
  const back = toImg(-unit[0], -unit[1]);
  const left = toImg(-unit[1], unit[0]);
  const right = toImg(unit[1], -unit[0]);
  const foot = toImg(dist * unit[0], dist * unit[1]);
  const src = KEYS.map((k) => SHEET_WORLD_ANCHORS[k]);
  const { dx, dy } = hog.line;
  const out: Mat3[] = [];
  const span = 1.5 * Math.max(W, H);
  const ts = cross ? [0] : [0, ...Array.from({ length: 17 }, (_, i) => -span + (2 * span * i) / 16)];
  for (const t of ts) {
    const hogc = cross ? { x: cross[0], y: cross[1] } : { x: foot.x + t * dx, y: foot.y + t * dy };
    const Hm = computeHomographyMatrix(src, [back, hogc, left, right]);
    if (Hm) out.push(Hm);
  }
  return out;
}

// ---------------------------------------------------------------------------------------------
// Point d'entrée image par image

/**
 * Calibre une image (RGBA, idéalement ~960 px de grand côté). Retourne null si la maison ou la hog line
 * ne sont pas reconnues (anneaux pâles, basse résolution...) : l'appelant se rabat alors sur l'ancienne méthode.
 */
export function calibrateFrameRings(rgba: Uint8ClampedArray, W: number, H: number): RingFrameResult | null {
  const img = prepareImage(rgba, W, H);
  // Hog lines candidates dans chaque famille de marquages (doublons colinéaires écartés)
  const hogs: HogLine[] = [];
  for (const m of img.masks) {
    for (const hog of detectHogs(m.mask, img.marking, img.gray, W, H)) {
      const k = hogs.findIndex((h) => isSameLine(h.line, hog.line, W, H));
      if (k < 0) hogs.push(hog);
      else if (hog.pts.x.length > hogs[k].pts.x.length) hogs[k] = hog;
    }
  }
  hogs.sort((a, b) => b.score - a.score);

  // Couples (hog line, maison) : cohérence géométrique = ellipse nette (contour majoritairement inlier,
  // sur tout le tour) et ligne qui passe nettement à l'écart de la maison (une ligne qui la coupe ou la frôle
  // est une ligne centrale, une tee line ou une back line). Aucune hypothèse sur l'orientation de l'image :
  // la hog line peut être dans n'importe quelle direction, de n'importe quel côté de la maison.
  // Les marquages neutres (sombres) regroupent aussi joueurs, ombres et décors : ils ne sont examinés que si
  // aucun anneau coloré net n'a été trouvé, et pénalisés.
  type Pair = { score: number; hog: HogLine; house: HouseCandidate; label: string };
  const pairs: Pair[] = [];
  const topHogs = hogs.slice(0, 12);
  // filtre des maisons neutres : plages mesurées le long de la normale des meilleures hog lines candidates
  const runDirs: Array<[number, number]> = [];
  for (const h of topHogs) {
    const d = nearestLatticeDir(h.line.nx, h.line.ny);
    if (!runDirs.some((r) => r[0] === d[0] && r[1] === d[1])) runDirs.push(d);
    if (runDirs.length >= 2) break;
  }
  const evalMasks = (masks: MarkingMask[]) => {
    for (const m of masks) {
      const houses: HouseCandidate[] = [];
      for (const d of m.neutral && runDirs.length ? runDirs : [undefined]) {
        for (const h of detectHouses(img, m, 4, d)) {
          const same = (o: HouseCandidate) =>
            Math.hypot(o.e12.cx - h.e12.cx, o.e12.cy - h.e12.cy) < 0.25 * o.e12.a &&
            Math.abs(o.e12.a - h.e12.a) < 0.25 * o.e12.a;
          if (!houses.some(same)) houses.push(h);
        }
      }
      for (const hog of topHogs) {
        for (const house of houses) {
          const hf = hogInEllipseFrame(house.e12, hog.line);
          if (hf.dist < 2.5) continue;
          // la hog line est du côté de la maison proche de la caméra (la back line est derrière la maison) :
          // ligne nettement du côté éloigné écartée ; ligne presque perpendiculaire à la direction de visée
          // (vue très oblique, indice indécis) gardée mais moins crédible
          let side = 1;
          if (house.far) {
            const zn = Math.hypot(house.far.z[0], house.far.z[1]);
            const c = (house.far.z[0] * hf.unit[0] + house.far.z[1] * hf.unit[1]) / Math.max(zn, 1e-9);
            if (zn >= 0.04) {
              if (c > 0.1) continue;
              side = 0.5 + 0.5 * Math.min(1, -c / 0.5);
            }
          }
          // anneaux intérieurs concentriques non retrouvés (logo, tache...) : candidat moins crédible
          const score =
            (house.nRing + hog.pts.x.length) *
            house.frac ** 3 *
            house.angCov ** 2 *
            (m.neutral ? 0.35 : 1) *
            (house.far ? side : 0.4);
          pairs.push({ score, hog, house, label: m.label });
        }
      }
    }
  };
  evalMasks(img.masks.filter((m) => !m.neutral));
  if (!pairs.some((p) => p.house.frac >= 0.9 && p.house.angCov >= 0.9)) evalMasks(img.masks.filter((m) => m.neutral));
  if (pairs.length === 0) return null;
  pairs.sort((a, b) => b.score - a.score);

  // Plusieurs maisons plausibles (pistes voisines) : on retient la première, par score, qui est reliée
  // à sa hog line par une ligne centrale visible ; sinon la meilleure.
  const options: Pair[] = [pairs[0]];
  for (const p of pairs.slice(1)) {
    if (options.length >= 4 || p.score < 0.3 * pairs[0].score) break;
    if (options.some((o) => Math.hypot(o.house.e12.cx - p.house.e12.cx, o.house.e12.cy - p.house.e12.cy) < 0.5 * o.house.e12.a))
      continue;
    options.push(p);
  }
  let yTop = Infinity;
  let yBot = -Infinity;
  for (const o of options) {
    const [ya, yb] = lineYRange(o.hog.line, W, H);
    yTop = Math.min(yTop, o.house.e12.cy - o.house.e12.a, ya);
    yBot = Math.max(yBot, o.house.e12.cy + o.house.e12.a, yb);
  }
  const bh = blackHat(img.gray, W, H, Math.max(0, yTop - 4), Math.min(H, yBot + 4));
  const sc = Math.max(W, H) / 960;

  type Solution = { Hm: Mat3; confidence: number; centerLine: boolean; pair: Pair };
  const solve = (o: Pair, cl: ReturnType<typeof detectCenterLine>): Solution | null => {
    const hog = o.hog;
    const house = o.house.refine();
    const F = new HomographyFitter(house.groups, hog.pts, sc);
    if (F.groups.length === 0) return null;
    // Multi-départ sur un sous-échantillon, puis ajustement complet du meilleur
    const multiStart = (cands: Mat3[]): Mat3 | null => {
      let bestFit: { H: Mat3; cost: number } | null = null;
      for (const H0 of cands) {
        const f = F.fit(H0, 15, 60);
        if (Number.isFinite(f.cost) && (!bestFit || f.cost < bestFit.cost)) bestFit = f;
      }
      return bestFit ? F.fit(bestFit.H, 100).H : null;
    };
    let Hm = multiStart(initCandidates(house, hog, W, H));
    if (!Hm) return null;
    for (const gate of [3, 2, 1.5]) {
      F.reassign(Hm, gate * sc, house.allc);
      if (F.groups.length === 0) return null;
      Hm = F.fit(Hm, 100).H;
    }
    let centerLine = false;
    if (cl) {
      F.lines = [{ pts: cl.pts, axis: 0, val: 0, name: 'center' }];
      centerLine = true;
      const H2 = multiStart([...initCandidates(house, hog, W, H, cl.cross), Hm]);
      if (H2) Hm = H2;
      for (const gate of [2, 1.5]) {
        F.reassign(Hm, gate * sc, house.allc);
        if (F.groups.length === 0) return null;
        Hm = F.fit(Hm, 100).H;
      }
    }
    const st = F.stats(Hm, sc);
    // sans ligne centrale, la position du centre le long de la hog line est mal contrainte : confiance réduite
    const confidence = Math.max(0, Math.min(1, 1.3 - st.med)) * st.inl * (centerLine ? 1 : 0.5);
    return { Hm, confidence, centerLine, pair: o };
  };

  let chosen = options[0];
  let cl: ReturnType<typeof detectCenterLine> = null;
  for (const o of options) {
    const c = detectCenterLine(bh, W, H, o.house.e12, o.hog, sc);
    if (c) {
      chosen = o;
      cl = c;
      break;
    }
  }
  const best = solve(chosen, cl);
  if (!best) return null;
  const { Hm, confidence, centerLine } = best;

  const points = {} as CalibrationPoints;
  for (const k of KEYS) {
    const a = SHEET_WORLD_ANCHORS[k];
    const [x, y] = applyH(Hm, a.x, a.y);
    if (!Number.isFinite(x) || !Number.isFinite(y)) return null;
    points[k] = { x: (x + 0.5) / W, y: (y + 0.5) / H };
  }
  const hl2 = best.pair.hog.line;
  // distance signée centre de l'image -> hog line, signe fixé par le côté de la maison (indépendant de l'orientation)
  const houseSide = -Math.sign(sideOf(hl2, best.pair.house.e12.cx, best.pair.house.e12.cy)) || 1;
  return {
    points,
    confidence,
    hogOffset: (sideOf(hl2, W / 2, H / 2) * houseSide) / H,
    hogAngle: Math.atan2(hl2.dy, hl2.dx),
    centerLine,
    houseMask: best.pair.label,
  };
}
