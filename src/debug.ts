/**
 * Page de debug : même pipeline que la page principale (calibration, tracker, raffinement HD),
 * avec source caméra ou vidéo locale, mesures de performance détaillées, overlays de diagnostic,
 * journal d'événements et export JSON.
 */
import './styles.css';
import './debug.css';
import {
  startTimerApp,
  type CalibrationDebugInfo,
  type FrameDebugInfo,
  type OverlayView,
  type SourceDebugInfo,
} from './app';
import { applyHomography, projectSheetPolyline, SHEET_CONSTANTS, type Point2D } from './geometry';
import { FRAME_STAGES, PerfRecorder, RollingStats, STAGE_LABELS, type FrameStage } from './perfStats';
import type { SplitMeasurement, TrackerDebugEvent, TrackerDebugSnapshot } from './tracker';
import { VideoFileSource } from './videoSource';

const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;

// ---------------------------------------------------------------------------------------------
// État de la page
// ---------------------------------------------------------------------------------------------

interface LogEntry {
  /** Heure murale (ISO) */
  at: string;
  /** Horodatage du pipeline (s) : temps média pour une vidéo, horloge pour la caméra */
  t: number | null;
  kind: string;
  message: string;
  data?: unknown;
}

interface FrameRecord {
  t: number;
  grab: number;
  detect: number;
  hdRead: number;
  hdCompute: number;
  state: number;
  track: number;
  overlay: number;
  total: number;
  hdReads: number;
  st: string;
  det: boolean;
}

interface Crossing {
  line: 'back' | 'hog';
  t: number;
  fine: boolean;
  throwId: number | null;
}

const MAX_LOG = 3000;
const MAX_FRAMES = 6000;
const MAX_LOG_DOM = 250;

const perf = new PerfRecorder(300);
const calibFrameStats = new RollingStats(120);
const log: LogEntry[] = [];
const frames: FrameRecord[] = [];
const calibRuns: CalibrationDebugInfo[] = [];
const crossings: Crossing[] = [];
let lastSnap: TrackerDebugSnapshot | null = null;
let lastFrame: FrameDebugInfo | null = null;
let lastVisibleState = '';
let lastBgKey = '';
let calibTotalMs = 0;
let currentFile: File | null = null;
let exhaustiveRunning = false;

const OVERLAYS = {
  grid: 'Grille homographie',
  landmarks: 'Repères calibration',
  mask: 'Masque premier plan',
  blobs: 'Candidats (blobs)',
  tracks: 'Pistes',
  hdZones: 'Zones HD',
  hdFine: 'Positions fines HD',
  crossings: 'Franchissements',
  stateBox: 'État tracker',
} as const;
type OverlayKey = keyof typeof OVERLAYS;
const TOGGLE_KEY = 'cst:debug:overlays:v1';
const overlayOn: Record<OverlayKey, boolean> = {
  grid: true,
  landmarks: true,
  mask: false,
  blobs: true,
  tracks: true,
  hdZones: true,
  hdFine: true,
  crossings: true,
  stateBox: true,
};
try {
  Object.assign(overlayOn, JSON.parse(localStorage.getItem(TOGGLE_KEY) ?? '{}'));
} catch {
  // préférences indisponibles
}

// ---------------------------------------------------------------------------------------------
// Journal
// ---------------------------------------------------------------------------------------------

const logEl = $<HTMLOListElement>('dbgLog');
const logCount = $<HTMLSpanElement>('dbgLogCount');

function fmtT(t: number | null): string {
  return t === null || !Number.isFinite(t) ? '—' : `${t.toFixed(3)} s`;
}

function addLog(kind: string, message: string, t: number | null = null, data?: unknown): void {
  const entry: LogEntry = { at: new Date().toISOString(), t, kind, message, data };
  log.push(entry);
  if (log.length > MAX_LOG) log.shift();
  const li = document.createElement('li');
  li.className = `dbg-log-${kind}`;
  const time = document.createElement('span');
  time.className = 'dbg-log-t';
  time.textContent = t === null ? entry.at.slice(11, 19) : fmtT(t);
  const tag = document.createElement('span');
  tag.className = 'dbg-log-kind';
  tag.textContent = kind;
  li.append(time, tag, document.createTextNode(message));
  logEl.prepend(li);
  while (logEl.childElementCount > MAX_LOG_DOM) logEl.lastElementChild?.remove();
  logCount.textContent = `(${log.length})`;
}

function onTrackerEvent(ev: TrackerDebugEvent): void {
  switch (ev.type) {
    case 'background': {
      // Les nouveaux essais périodiques sans glace ne sont journalisés qu'au changement d'état
      const key = `${ev.state}`;
      if (ev.reason.startsWith('nouvel essai') && key === lastBgKey) return;
      lastBgKey = key;
      addLog(
        'glace',
        `Glace vide capturée (${ev.reason}) : ${(ev.iceFraction * 100).toFixed(0)} % de glace reconnue → ${ev.state}`,
        ev.t,
        ev,
      );
      break;
    }
    case 'disturbance':
      addLog('caméra', ev.active ? 'Mouvement global de caméra détecté' : 'Image de nouveau stable', ev.t, ev);
      break;
    case 'timing-start':
      crossings.push({ line: 'back', t: ev.tBack, fine: false, throwId: null });
      addLog('lancer', `Back line franchie (grossier) à ${fmtT(ev.tBack)}, x = ${ev.sheetX.toFixed(2)} m`, ev.t, ev);
      break;
    case 'timing-confirmed': {
      const last = crossings[crossings.length - 1];
      if (last && last.line === 'back') {
        last.t = ev.tBack;
        last.fine = ev.tBack !== ev.tBackCoarse;
      }
      addLog(
        'lancer',
        `Glisse validée : back ${fmtT(ev.tBack)} (grossier ${fmtT(ev.tBackCoarse)}, fin ${fmtT(ev.tBackFine)})`,
        ev.t,
        ev,
      );
      break;
    }
    case 'throw-rejected':
      addLog('rejet', `Lancer rejeté : ${ev.reason}`, ev.t, ev);
      break;
    case 'split': {
      crossings.push({ line: 'hog', t: ev.tHog, fine: ev.fineUsed, throwId: ev.id });
      for (let i = crossings.length - 2; i >= 0; i--) {
        if (crossings[i].line === 'back' && crossings[i].throwId === null) {
          crossings[i].throwId = ev.id;
          break;
        }
      }
      addLog(
        'split',
        `Lancer #${ev.id} : ${ev.splitSec.toFixed(3)} s (back ${fmtT(ev.tBack)} → hog ${fmtT(ev.tHog)}, hog grossier ${fmtT(ev.tHogCoarse)}, fin ${fmtT(ev.tHogFine)}${ev.fineUsed ? ' retenu' : ' non retenu'})`,
        ev.t,
        ev,
      );
      break;
    }
    case 'rearm':
      addLog('état', `Réarmement : ${ev.reason}`, ev.t, ev);
      break;
  }
  while (crossings.length > 12) crossings.shift();
}

// ---------------------------------------------------------------------------------------------
// Crochets du pipeline
// ---------------------------------------------------------------------------------------------

function onFrame(info: FrameDebugInfo): void {
  lastFrame = info;
  const snap = lastSnap;
  const tm = snap?.timings ?? { detectMs: 0, hdMs: 0, stateMs: 0 };
  const hdCompute = Math.max(0, tm.hdMs - info.hdReadMs);
  perf.record('grab', info.grabMs);
  perf.record('detect', tm.detectMs);
  perf.record('hdRead', info.hdReadMs);
  perf.record('hdCompute', hdCompute);
  perf.record('state', tm.stateMs);
  perf.record('track', info.trackMs);
  perf.record('overlay', info.overlayMs);
  perf.record('total', info.totalMs);
  perf.processedRate.tick(info.nowMs);
  if (info.presentedFrames !== null) {
    perf.presentedRate.push(info.nowMs, info.presentedFrames);
    perf.drops.onFrame(info.presentedFrames);
  } else {
    perf.drops.onFrame(undefined);
  }
  if (app.isFileMode() && info.mediaTime !== null && !app.video.paused) {
    fileSource.observeMediaTime(info.mediaTime);
  }

  frames.push({
    t: round3(info.t),
    grab: round3(info.grabMs),
    detect: round3(tm.detectMs),
    hdRead: round3(info.hdReadMs),
    hdCompute: round3(hdCompute),
    state: round3(tm.stateMs),
    track: round3(info.trackMs),
    overlay: round3(info.overlayMs),
    total: round3(info.totalMs),
    hdReads: info.hdReadCount,
    st: snap ? snap.internalState + (snap.timingConfirmed ? '+' : '') : info.result.state,
    det: info.result.detection !== null,
  });
  if (frames.length > MAX_FRAMES) frames.shift();

  if (info.result.state !== lastVisibleState) {
    addLog('état', `${lastVisibleState || '—'} → ${info.result.state}`, info.t);
    lastVisibleState = info.result.state;
  }
}

function onCalibration(info: CalibrationDebugInfo): void {
  calibRuns.push(info);
  calibTotalMs += info.totalMs;
  for (const f of info.frames) calibFrameStats.push(f.computeMs);
  const perFrame = info.frames
    .map((f) => `${f.confidence === null ? '∅' : f.confidence.toFixed(2)}${f.centerLine ? 'c' : ''}`)
    .join(' ');
  addLog(
    'calib',
    `Calibration ${info.fallbackUsed ? 'de repli (ancienne méthode)' : 'anneaux'} : confiance ${info.result.confidence.toFixed(2)}` +
      `${info.fused ? `, fusion ${info.fused.confidence.toFixed(2)} sur ${info.fused.framesUsed ?? '?'} image(s)` : ', aucune image exploitable'}` +
      `${info.fused?.cameraMoved ? ', caméra bougée' : ''} — par image : ${perFrame} — ${info.totalMs.toFixed(0)} ms (${info.frames[0]?.thread ?? '?'})`,
    lastFrame?.t ?? null,
    info,
  );
}

function onSource(info: SourceDebugInfo): void {
  perf.reset();
  lastVisibleState = '';
  const s = info.trackSettings;
  addLog(
    'source',
    info.kind === 'camera'
      ? `Caméra « ${info.label} » : ${info.videoWidth}×${info.videoHeight}` +
          `${s?.frameRate ? ` @ ${Number(s.frameRate).toFixed(0)} fps` : ''} (${info.constraintsUsed ?? ''})`
      : `Vidéo « ${info.label} » : ${info.videoWidth}×${info.videoHeight}, ${app.video.duration.toFixed(2)} s`,
    null,
    info,
  );
  updateSourceUi();
}

function onSplit(m: SplitMeasurement): void {
  // Le détail est journalisé par l'événement « split » du tracker ; ici on garde le résultat affiché
  void m;
}

// ---------------------------------------------------------------------------------------------
// Overlays de diagnostic
// ---------------------------------------------------------------------------------------------

const maskCanvas = document.createElement('canvas');
const maskCtx = maskCanvas.getContext('2d')!;

function drawDebugOverlay(ctx: CanvasRenderingContext2D, view: OverlayView): void {
  const snap = app.tracker.getDebugSnapshot();
  lastSnap = snap;
  const { rect, homography } = view;
  const toScreen = (p: Point2D): Point2D | null =>
    homography ? applyHomography(homography.sheetToImage, p) : null;

  // Masque de premier plan (résolution de traitement)
  if (overlayOn.mask && snap.mask && snap.mask.width > 0) {
    const { width, height, data } = snap.mask;
    if (maskCanvas.width !== width || maskCanvas.height !== height) {
      maskCanvas.width = width;
      maskCanvas.height = height;
    }
    const img = maskCtx.createImageData(width, height);
    const px = img.data;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (v === 0) continue;
      const o = i * 4;
      if (v === 2) {
        px[o] = 255;
        px[o + 1] = 40;
        px[o + 2] = 200;
        px[o + 3] = 170;
      } else {
        px[o] = 250;
        px[o + 1] = 220;
        px[o + 2] = 40;
        px[o + 3] = 120;
      }
    }
    maskCtx.putImageData(img, 0, 0);
    ctx.imageSmoothingEnabled = false;
    ctx.drawImage(maskCanvas, rect.x, rect.y, rect.width, rect.height);
    ctx.imageSmoothingEnabled = true;
  }

  const poly = (pts: Point2D[], color: string, width: number, dash: number[] = []) => {
    if (pts.length < 2) return;
    ctx.save();
    ctx.strokeStyle = color;
    ctx.lineWidth = width;
    ctx.setLineDash(dash);
    ctx.beginPath();
    ctx.moveTo(pts[0].x, pts[0].y);
    for (let i = 1; i < pts.length; i++) ctx.lineTo(pts[i].x, pts[i].y);
    ctx.stroke();
    ctx.restore();
  };
  const label = (text: string, x: number, y: number, color = '#fff', size = 10) => {
    ctx.save();
    ctx.font = `600 ${size}px ui-monospace, Menlo, monospace`;
    ctx.lineWidth = 3;
    ctx.strokeStyle = 'rgba(0,0,0,0.85)';
    ctx.fillStyle = color;
    ctx.strokeText(text, x, y);
    ctx.fillText(text, x, y);
    ctx.restore();
  };

  // Grille de l'homographie (pas de 1 m en Y, 0,5 m en X) sur le couloir analysé
  if (overlayOn.grid && homography) {
    const yMin = -3.4;
    const yMax = 7.8;
    for (let x = -2; x <= 2.001; x += 0.5) {
      poly(projectSheetPolyline(homography, [{ x, y: yMin }, { x, y: yMax }]), 'rgba(147, 197, 253, 0.35)', 1);
    }
    for (let y = -3; y <= 7.001; y += 1) {
      const pts = projectSheetPolyline(homography, [{ x: -2, y }, { x: 2, y }]);
      poly(pts, 'rgba(147, 197, 253, 0.35)', 1);
      if (pts.length) label(`${y} m`, pts[pts.length - 1].x + 3, pts[pts.length - 1].y + 3, 'rgba(191,219,254,0.9)', 9);
    }
  }

  // Repères de calibration (toujours visibles, même verrouillés)
  if (overlayOn.landmarks) {
    const cal = view.calibration;
    for (const p of Object.values(cal) as Point2D[]) {
      const sx = rect.x + p.x * rect.width;
      const sy = rect.y + p.y * rect.height;
      ctx.save();
      ctx.strokeStyle = '#fde047';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(sx - 6, sy);
      ctx.lineTo(sx + 6, sy);
      ctx.moveTo(sx, sy - 6);
      ctx.lineTo(sx, sy + 6);
      ctx.stroke();
      ctx.restore();
      label(`${p.x.toFixed(3)}, ${p.y.toFixed(3)}`, sx + 8, sy + 14, '#fde047', 9);
    }
  }

  // Zones HD (rectangles lus dans l'image pleine résolution)
  if (overlayOn.hdZones && view.videoWidth > 0) {
    for (const z of snap.hdZones) {
      const x = rect.x + (z.crop.x / view.videoWidth) * rect.width;
      const y = rect.y + (z.crop.y / view.videoHeight) * rect.height;
      const w = (z.crop.w / view.videoWidth) * rect.width;
      const h = (z.crop.h / view.videoHeight) * rect.height;
      const name = z.lineY === SHEET_CONSTANTS.Y_HOG_M ? 'hog' : 'back';
      const active = snap.hdActive && z.lastSampleT !== null && lastFrame !== null && Math.abs(lastFrame.t - z.lastSampleT) < 0.05;
      ctx.save();
      ctx.strokeStyle = active ? 'rgba(232, 121, 249, 0.95)' : 'rgba(232, 121, 249, 0.4)';
      ctx.lineWidth = active ? 2 : 1;
      ctx.setLineDash([5, 4]);
      ctx.strokeRect(x, y, w, h);
      ctx.restore();
      label(
        `HD ${name} ${z.crop.w}×${z.crop.h}→${z.out.w}×${z.out.h}${z.valid ? '' : ' (invalide)'}`,
        x + 3,
        y + 11,
        '#f0abfc',
        9,
      );
    }
  }

  // Positions fines (centre de la pierre mesuré en pleine résolution)
  if (overlayOn.hdFine) {
    for (const z of snap.hdZones) {
      for (const tr of z.tracks) {
        const pts = tr.map((o) => toScreen({ x: o.centerX, y: o.centerY })).filter((p): p is Point2D => p !== null);
        if (tr.length >= 3) poly(pts, 'rgba(34, 211, 238, 0.9)', 1.5);
        for (const p of pts) {
          ctx.fillStyle = tr.length >= 3 ? '#22d3ee' : 'rgba(34, 211, 238, 0.45)';
          ctx.fillRect(p.x - 1.5, p.y - 1.5, 3, 3);
        }
      }
    }
  }

  // Candidats (blobs) de la détection grossière
  if (overlayOn.blobs) {
    const maxScore = Math.max(1e-6, ...snap.candidates.map((c) => c.score));
    for (const c of snap.candidates) {
      const p = toScreen({ x: c.sheetX, y: c.sheetY });
      if (!p) continue;
      const best = c.score === maxScore;
      ctx.save();
      ctx.strokeStyle = best ? '#fb923c' : 'rgba(251, 146, 60, 0.6)';
      ctx.lineWidth = best ? 2 : 1;
      ctx.beginPath();
      ctx.arc(p.x, p.y, 6 + Math.min(10, c.strongCount / 6), 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();
      label(`${c.score.toFixed(2)} n${c.strongCount}`, p.x + 8, p.y - 6, '#fdba74', 9);
    }
    if (snap.rawDetection) {
      const p = toScreen({ x: snap.rawDetection.sheetX, y: snap.rawDetection.sheetY });
      if (p) {
        ctx.save();
        ctx.strokeStyle = '#f97316';
        ctx.lineWidth = 1.5;
        ctx.strokeRect(p.x - 5, p.y - 5, 10, 10);
        ctx.restore();
      }
    }
  }

  // Pistes : READY (jaune) et chronométrage (orange plein si validée)
  if (overlayOn.tracks) {
    const trackPts = (tr: Array<{ x: number; y: number }>) =>
      tr.map((p) => toScreen({ x: p.x, y: p.y })).filter((p): p is Point2D => p !== null);
    poly(trackPts(snap.readyTrack), 'rgba(250, 204, 21, 0.9)', 2, [4, 3]);
    poly(trackPts(snap.timingTrack), snap.timingConfirmed ? '#22c55e' : '#f59e0b', 3);
  }

  // Franchissements datés près des lignes
  if (overlayOn.crossings && homography) {
    const hw = SHEET_CONSTANTS.SHEET_HALF_WIDTH_M;
    const shown = crossings.slice(-4);
    const perLine: Record<string, number> = { back: 0, hog: 0 };
    for (let i = shown.length - 1; i >= 0; i--) {
      const c = shown[i];
      const y = c.line === 'back' ? SHEET_CONSTANTS.Y_BACK_M : SHEET_CONSTANTS.Y_HOG_M;
      const end = toScreen({ x: hw, y });
      if (!end) continue;
      const k = perLine[c.line]++;
      if (k > 1) continue;
      label(
        `${c.line} ${c.t.toFixed(3)} s${c.fine ? ' (fin)' : ''}${c.throwId !== null ? ` #${c.throwId}` : ''}`,
        end.x + 4,
        end.y - 4 + k * 12,
        c.line === 'back' ? '#67e8f9' : '#fca5a5',
        10,
      );
    }
  }

  // Boîte d'état du tracker (bas gauche de l'image)
  if (overlayOn.stateBox) {
    const lines = [
      `état ${snap.internalState}${snap.timingConfirmed ? ' (validé)' : ''} → affiché ${snap.state}`,
      `glace ${(snap.iceFraction * 100).toFixed(0)}% ${snap.iceRecognized ? 'reconnue' : 'NON reconnue'} · fond ${snap.hasBackground ? 'capturé' : 'absent'}`,
      `caméra ${snap.globalDisturbance ? 'EN MOUVEMENT' : 'stable'} · diff ${(snap.diffFraction * 100).toFixed(0)}% · mvt ${(snap.motionFraction * 100).toFixed(0)}%`,
      `HD ${snap.hdActive ? 'active' : 'inactive'}${snap.pendingHog ? ' · hog en attente' : ''}${snap.tBack !== null ? ` · tBack ${snap.tBack.toFixed(3)}` : ''}`,
    ];
    ctx.save();
    ctx.font = '600 10px ui-monospace, Menlo, monospace';
    const w = Math.max(...lines.map((l) => ctx.measureText(l).width)) + 12;
    const h = lines.length * 13 + 8;
    const x = rect.x + 6;
    // Au-dessus de la barre de boutons de la scène
    const y = Math.min(rect.y + rect.height, ctx.canvas.clientHeight - 64) - h - 6;
    ctx.fillStyle = 'rgba(2, 6, 23, 0.72)';
    ctx.fillRect(x, y, w, h);
    ctx.fillStyle = snap.globalDisturbance || !snap.iceRecognized ? '#fca5a5' : '#e2e8f0';
    lines.forEach((l, i) => ctx.fillText(l, x + 6, y + 15 + i * 13));
    ctx.restore();
  }
}

// ---------------------------------------------------------------------------------------------
// Démarrage du pipeline
// ---------------------------------------------------------------------------------------------

const app = startTimerApp({
  // Calibration séparée de la page principale : tester une vidéo n'écrase pas les repères du direct
  storageKey: 'cst:calibration:debug:v1',
  autoStartCamera: false,
  debug: { onFrame, drawOverlay: drawDebugOverlay, onCalibration, onSource, onSplit },
});
app.tracker.setDebugListener(onTrackerEvent);
const fileSource = new VideoFileSource(app.video);

// ---------------------------------------------------------------------------------------------
// Source vidéo : lecture, vitesse, pas à pas, analyse exhaustive
// ---------------------------------------------------------------------------------------------

const fileInput = $<HTMLInputElement>('dbgFile');
const sourceLabel = $<HTMLSpanElement>('dbgSourceLabel');
const playbackRow = $<HTMLDivElement>('dbgPlayback');
const playbackInfo = $<HTMLDivElement>('dbgPlaybackInfo');
const frameInfo = $<HTMLSpanElement>('dbgFrameInfo');
const btnPlay = $<HTMLButtonElement>('dbgPlay');
const btnStep = $<HTMLButtonElement>('dbgStep');
const btnStepBack = $<HTMLButtonElement>('dbgStepBack');
const btnRewind = $<HTMLButtonElement>('dbgRewind');
const btnExhaustive = $<HTMLButtonElement>('dbgExhaustive');
const speedSel = $<HTMLSelectElement>('dbgSpeed');
const loopChk = $<HTMLInputElement>('dbgLoop');
const seek = $<HTMLInputElement>('dbgSeek');

function updateSourceUi(): void {
  const info = app.getSourceInfo();
  const file = info.kind === 'file';
  playbackRow.hidden = !file;
  playbackInfo.hidden = !file;
  seek.hidden = !file;
  sourceLabel.textContent =
    info.kind === 'none' ? 'aucune' : `${info.kind === 'camera' ? 'caméra' : info.label} · ${info.videoWidth}×${info.videoHeight}`;
  btnPlay.textContent = app.video.paused ? '▶' : '⏸';
  btnExhaustive.textContent = exhaustiveRunning ? 'Arrêter' : 'Toutes les images';
  btnExhaustive.classList.toggle('active', exhaustiveRunning);
}

fileInput.addEventListener('change', () => {
  const file = fileInput.files?.[0];
  fileInput.value = '';
  if (!file) return;
  exhaustiveRunning = false;
  currentFile = file;
  fileSource.reset();
  crossings.length = 0;
  void app
    .loadVideoFile(file, { autoplay: true, loop: loopChk.checked })
    .then(() => {
      app.video.playbackRate = Number(speedSel.value);
      updateSourceUi();
    })
    .catch((err: unknown) => addLog('erreur', `Lecture impossible : ${err instanceof Error ? err.message : String(err)}`));
});

btnPlay.addEventListener('click', () => {
  exhaustiveRunning = false;
  if (app.video.paused) {
    if (app.video.ended) app.video.currentTime = 0;
    void app.video.play();
  } else {
    app.video.pause();
  }
});

speedSel.addEventListener('change', () => fileSource.setRate(Number(speedSel.value)));
loopChk.addEventListener('change', () => {
  app.video.loop = loopChk.checked;
});

btnStep.addEventListener('click', async () => {
  exhaustiveRunning = false;
  const r = await fileSource.step(1);
  if (r) app.processCurrentFrame(r.timestamp);
});

btnStepBack.addEventListener('click', async () => {
  // Recul : affichage seulement (le tracker n'accepte pas un temps qui recule)
  exhaustiveRunning = false;
  await fileSource.step(-1);
  app.redraw();
});

btnRewind.addEventListener('click', async () => {
  exhaustiveRunning = false;
  await fileSource.rewind();
  app.resetRun();
  crossings.length = 0;
  app.redraw();
});

seek.addEventListener('input', () => {
  exhaustiveRunning = false;
  const d = app.video.duration;
  if (!Number.isFinite(d)) return;
  app.video.pause();
  app.video.currentTime = (Number(seek.value) / 1000) * d;
});
app.video.addEventListener('seeked', () => app.redraw());

/**
 * Analyse déterministe : chaque image de la vidéo est traitée, dans l'ordre, horodatée i / fps
 * (comme les tests sur vidéos réelles), quelle que soit la vitesse de l'appareil.
 */
async function runExhaustive(): Promise<void> {
  if (exhaustiveRunning) {
    exhaustiveRunning = false;
    return;
  }
  exhaustiveRunning = true;
  updateSourceUi();
  const v = app.video;
  // Cadence native inconnue : courte lecture pour l'estimer
  if (!fileSource.fpsIsEstimated) {
    v.playbackRate = 1;
    await v.play().catch(() => undefined);
    await new Promise((r) => window.setTimeout(r, 700));
    v.pause();
    v.playbackRate = Number(speedSel.value);
  }
  addLog('source', `Analyse de toutes les images à ${fileSource.fps} fps (${fileSource.frameCount} images)`);
  perf.reset();
  crossings.length = 0;
  await fileSource.rewind();
  app.resetRun();
  app.processCurrentFrame(0);
  let n = 1;
  const t0 = performance.now();
  while (exhaustiveRunning) {
    const r = await fileSource.step(1);
    if (!r) break;
    app.processCurrentFrame(r.timestamp);
    n++;
    if (n % 4 === 0) await new Promise((res) => window.setTimeout(res, 0));
  }
  const dt = (performance.now() - t0) / 1000;
  addLog('source', `Analyse ${exhaustiveRunning ? 'terminée' : 'interrompue'} : ${n} images en ${dt.toFixed(1)} s (${(n / dt).toFixed(1)} img/s)`);
  exhaustiveRunning = false;
  updateSourceUi();
}
btnExhaustive.addEventListener('click', () => void runExhaustive());

app.video.addEventListener('play', updateSourceUi);
app.video.addEventListener('pause', updateSourceUi);
app.video.addEventListener('ended', updateSourceUi);

// ---------------------------------------------------------------------------------------------
// Panneau de performances et d'état (rafraîchi 4 fois par seconde)
// ---------------------------------------------------------------------------------------------

const ratesEl = $<HTMLDivElement>('dbgRates');
const perfBody = $<HTMLTableElement>('dbgPerfTable').tBodies[0];
const calibPerfEl = $<HTMLDivElement>('dbgCalibPerf');
const deviceEl = $<HTMLDivElement>('dbgDevice');
const trackerEl = $<HTMLDivElement>('dbgTracker');

function kv(rows: Array<[string, string]>): string {
  return rows.map(([k, v]) => `<div><span>${escapeHtml(k)}</span><b>${escapeHtml(v)}</b></div>`).join('');
}

function escapeHtml(s: string): string {
  return s.replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]!);
}

function f1(v: number): string {
  return Number.isFinite(v) ? v.toFixed(1) : '—';
}

function deviceInfo() {
  const nav = navigator as Navigator & { deviceMemory?: number };
  return {
    userAgent: navigator.userAgent,
    hardwareConcurrency: navigator.hardwareConcurrency ?? null,
    deviceMemoryGb: nav.deviceMemory ?? null,
    devicePixelRatio: window.devicePixelRatio,
    screen: `${screen.width}×${screen.height}`,
    viewport: `${window.innerWidth}×${window.innerHeight}`,
    requestVideoFrameCallback: 'requestVideoFrameCallback' in HTMLVideoElement.prototype,
    workerSupported: typeof Worker !== 'undefined',
  };
}

function playbackQuality(): { dropped: number; total: number } | null {
  const v = app.video as HTMLVideoElement & { getVideoPlaybackQuality?: () => VideoPlaybackQuality };
  if (!v.getVideoPlaybackQuality) return null;
  const q = v.getVideoPlaybackQuality();
  return { dropped: q.droppedVideoFrames, total: q.totalVideoFrames };
}

function perfSnapshot() {
  const now = performance.now();
  const src = app.getSourceInfo();
  return {
    stages: perf.summaries(),
    totals: perf.totals(),
    processedFps: perf.processedRate.rate(now),
    presentedFps: perf.presentedRate.rate(),
    cameraSettingsFps: src.trackSettings?.frameRate ?? null,
    videoFps: src.kind === 'file' ? fileSource.fps : null,
    framesProcessed: perf.drops.processed,
    framesSkipped: perf.drops.dropped,
    skipRatio: perf.drops.dropRatio(),
    playbackQuality: playbackQuality(),
    processingResolution: lastFrame ? `${lastFrame.procWidth}×${lastFrame.procHeight}` : null,
    calibration: {
      runs: calibRuns.length,
      totalMs: calibTotalMs,
      perFrameComputeMs: calibFrameStats.summary(),
    },
    threads: {
      tracking: 'main',
      calibration: calibRuns.length ? calibRuns[calibRuns.length - 1].frames[0]?.thread ?? null : null,
    },
  };
}

function refreshPanel(): void {
  const p = perfSnapshot();
  const src = app.getSourceInfo();
  const s = src.trackSettings;
  ratesEl.innerHTML = kv([
    ['Traité', `${f1(p.processedFps)} img/s`],
    [
      src.kind === 'camera' ? 'Caméra (présenté)' : 'Vidéo (présenté)',
      `${f1(p.presentedFps)} img/s${p.cameraSettingsFps ? ` · réglage ${f1(Number(p.cameraSettingsFps))}` : ''}${p.videoFps ? ` · natif ${p.videoFps}` : ''}`,
    ],
    ['Images sautées', `${p.framesSkipped} / ${p.framesProcessed + p.framesSkipped} (${(p.skipRatio * 100).toFixed(1)} %)`],
    ...(p.playbackQuality ? ([['Lecteur (perdues)', `${p.playbackQuality.dropped} / ${p.playbackQuality.total}`]] as Array<[string, string]>) : []),
    ['Résolution reçue', src.videoWidth ? `${src.videoWidth}×${src.videoHeight}` : '—'],
    ...(s
      ? ([
          ['Réglages piste', `${s.width ?? '?'}×${s.height ?? '?'} ${s.facingMode ?? ''} ${(s as MediaTrackSettings & { resizeMode?: string }).resizeMode ?? ''}`],
          ['Contraintes', src.constraintsUsed ?? '—'],
        ] as Array<[string, string]>)
      : []),
    ['Traitement', p.processingResolution ?? '—'],
    ['Threads', `suivi : fil principal · calibration : ${p.threads.calibration ?? '—'}`],
  ]);

  perfBody.innerHTML = FRAME_STAGES.map((st: FrameStage) => {
    const s2 = p.stages[st];
    const warn = st === 'total' && s2.p95 > 1000 / 30 ? ' class="warn"' : '';
    return `<tr${warn}><td>${STAGE_LABELS[st]}</td><td>${f1(s2.median)}</td><td>${f1(s2.p95)}</td><td>${f1(s2.max)}</td></tr>`;
  }).join('');

  const cs = p.calibration.perFrameComputeMs;
  calibPerfEl.innerHTML = kv([
    ['Calibration', `${p.calibration.runs} run(s) · total ${f1(p.calibration.totalMs)} ms`],
    ['Par image (calcul)', cs.n ? `méd. ${f1(cs.median)} · p95 ${f1(cs.p95)} · max ${f1(cs.max)} ms` : '—'],
  ]);

  const snap = lastSnap;
  trackerEl.innerHTML = snap
    ? kv([
        ['État', `${snap.internalState}${snap.timingConfirmed ? ' (validé)' : ''} → ${snap.state}`],
        ['Glace', `${(snap.iceFraction * 100).toFixed(0)} % · ${snap.iceRecognized ? 'reconnue' : 'non reconnue'}`],
        ['Fond (glace vide)', snap.hasBackground ? 'capturé' : 'absent'],
        ['Caméra', snap.globalDisturbance ? 'en mouvement' : 'stable'],
        ['Diff. fond / mouvement', `${(snap.diffFraction * 100).toFixed(1)} % / ${(snap.motionFraction * 100).toFixed(1)} %`],
        ['Candidats', `${snap.candidates.length}${snap.rawDetection ? ` · brut y=${snap.rawDetection.sheetY.toFixed(2)} m` : ''}`],
        ['Pistes', `ready ${snap.readyTrack.length} · timing ${snap.timingTrack.length}`],
        ['HD', `${snap.hdActive ? 'active' : 'inactive'} · ${snap.hdZones.map((z) => `${z.tracks.length} piste(s)`).join(' / ')}`],
        ['Calibration', calibText()],
      ])
    : '<div class="dbg-muted">En attente d’images…</div>';

  if (app.isFileMode()) {
    const d = app.video.duration;
    frameInfo.textContent = `${app.video.currentTime.toFixed(3)} / ${Number.isFinite(d) ? d.toFixed(2) : '?'} s · image ${fileSource.currentFrame}/${fileSource.frameCount} · ${fileSource.fps}${fileSource.fpsIsEstimated ? '' : ' (défaut)'} fps`;
    if (Number.isFinite(d) && d > 0 && document.activeElement !== seek) {
      seek.value = String(Math.round((app.video.currentTime / d) * 1000));
    }
  }
}

function calibText(): string {
  const c = app.getCalibration();
  const run = calibRuns[calibRuns.length - 1];
  return `${run ? `conf. ${run.result.confidence.toFixed(2)} · ` : ''}back (${c.backCenter.x.toFixed(3)}, ${c.backCenter.y.toFixed(3)}) hog (${c.hogCenter.x.toFixed(3)}, ${c.hogCenter.y.toFixed(3)})`;
}

const dev = deviceInfo();
deviceEl.innerHTML = kv([
  ['Appareil', dev.userAgent],
  ['Cœurs / DPR', `${dev.hardwareConcurrency ?? '?'} cœurs · DPR ${dev.devicePixelRatio}${dev.deviceMemoryGb ? ` · ${dev.deviceMemoryGb} Go` : ''}`],
  ['Écran / fenêtre', `${dev.screen} · ${dev.viewport}`],
  ['APIs', `rVFC ${dev.requestVideoFrameCallback ? 'oui' : 'non'} · Worker ${dev.workerSupported ? 'oui' : 'non'}`],
]);

window.setInterval(refreshPanel, 250);
refreshPanel();

$<HTMLButtonElement>('dbgResetPerf').addEventListener('click', () => {
  perf.reset();
  calibFrameStats.reset();
  frames.length = 0;
  addLog('perf', 'Statistiques remises à zéro');
});

// ---------------------------------------------------------------------------------------------
// Interrupteurs d'overlays
// ---------------------------------------------------------------------------------------------

const togglesEl = $<HTMLDivElement>('dbgToggles');
for (const key of Object.keys(OVERLAYS) as OverlayKey[]) {
  const lab = document.createElement('label');
  lab.className = 'dbg-check';
  const input = document.createElement('input');
  input.type = 'checkbox';
  input.checked = overlayOn[key];
  input.addEventListener('change', () => {
    overlayOn[key] = input.checked;
    try {
      localStorage.setItem(TOGGLE_KEY, JSON.stringify(overlayOn));
    } catch {
      // préférences indisponibles
    }
    app.redraw();
  });
  lab.append(input, document.createTextNode(` ${OVERLAYS[key]}`));
  togglesEl.append(lab);
}

// ---------------------------------------------------------------------------------------------
// Journal : vider, exporter
// ---------------------------------------------------------------------------------------------

$<HTMLButtonElement>('dbgClearLog').addEventListener('click', () => {
  log.length = 0;
  logEl.innerHTML = '';
  logCount.textContent = '';
});

function round3(v: number): number {
  return Math.round(v * 1000) / 1000;
}

function buildExport() {
  const src = app.getSourceInfo();
  return {
    format: 'cst-debug-v1',
    exportedAt: new Date().toISOString(),
    page: location.href,
    device: deviceInfo(),
    source: {
      ...src,
      file: currentFile
        ? {
            name: currentFile.name,
            sizeBytes: currentFile.size,
            type: currentFile.type,
            durationSec: app.video.duration,
            fps: fileSource.fps,
            fpsEstimated: fileSource.fpsIsEstimated,
          }
        : null,
    },
    calibration: app.getCalibration(),
    perf: perfSnapshot(),
    calibrationRuns: calibRuns,
    events: log,
    frames,
  };
}

$<HTMLButtonElement>('dbgExport').addEventListener('click', () => {
  const data = buildExport();
  const blob = new Blob([JSON.stringify(data, null, 1)], { type: 'application/json' });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  const stamp = new Date().toISOString().replace(/[:.]/g, '-').slice(0, 19);
  a.href = url;
  a.download = `cst-debug-${stamp}.json`;
  document.body.append(a);
  a.click();
  a.remove();
  window.setTimeout(() => URL.revokeObjectURL(url), 5000);
  addLog('export', `Export JSON : ${log.length} événements, ${frames.length} images`);
});

// Accès console pour l'analyse (ex. depuis les outils de développement)
(window as unknown as { cstDebug: unknown }).cstDebug = { app, perf, log, frames, calibRuns, buildExport };

addLog('source', 'Page de debug prête : choisissez la caméra ou une vidéo locale.');
updateSourceUi();
