/**
 * Cœur de l'application, partagé par la page principale (chronométrage en direct à la caméra)
 * et la page de debug (même pipeline, avec source vidéo, mesures de performance et overlays de diagnostic).
 * Sans crochets de debug, aucune mesure n'est faite : la page principale ne paie rien.
 */
import { fuseRingResults, legacyFallback, RING_MIN_CONFIDENCE, type AutoCalibrationResult } from './autoCalibrate';
import {
  buildSheetHomography,
  createDefaultCalibration,
  projectSheetCircle,
  projectSheetPolyline,
  scaleCalibration,
  SHEET_CONSTANTS,
  type CalibrationKey,
  type CalibrationPoints,
  type Point2D,
  type SheetHomography,
} from './geometry';
import { calibrateFrameRings, RING_CALIBRATION_LONG_SIDE, type RingFrameResult } from './ringCalibration';
import {
  SplitTracker,
  type FrameProcessResult,
  type HdFrameSource,
  type SplitMeasurement,
  type StoneDetection,
} from './tracker';

export const PROCESS_LONG_SIDE = 480;
/** Auto-calibration : 6 images à ~960 px sur ~2,5 s, analysées hors du fil principal */
const CALIB_FRAMES = 6;
const CALIB_INTERVAL_MS = 450;

export interface VideoRect {
  x: number;
  y: number;
  width: number;
  height: number;
}

/** Repère d'affichage de l'overlay (pixels CSS du canvas) */
export interface OverlayView {
  rect: VideoRect;
  videoWidth: number;
  videoHeight: number;
  /** Homographie glace (m) -> écran, ou null si la calibration est dégénérée */
  homography: SheetHomography | null;
  calibration: CalibrationPoints;
}

/** Mesures d'une image traitée (page de debug uniquement) */
export interface FrameDebugInfo {
  /** Horodatage passé au tracker (s) */
  t: number;
  nowMs: number;
  mediaTime: number | null;
  presentedFrames: number | null;
  grabMs: number;
  trackMs: number;
  hdReadMs: number;
  hdReadCount: number;
  hdReadPixels: number;
  overlayMs: number;
  totalMs: number;
  procWidth: number;
  procHeight: number;
  result: FrameProcessResult;
}

export interface CalibrationFrameDebug {
  captureMs: number;
  /** Durée de calcul (dans le worker, ou sur le fil principal) */
  computeMs: number;
  /** Aller-retour complet (transfert + attente + calcul) */
  roundTripMs: number;
  thread: 'worker' | 'main';
  width: number;
  height: number;
  confidence: number | null;
  centerLine: boolean | null;
  houseMask: string | null;
}

export interface CalibrationDebugInfo {
  totalMs: number;
  frames: CalibrationFrameDebug[];
  fused: { confidence: number; method?: string; framesUsed?: number; cameraMoved?: boolean } | null;
  fallbackUsed: boolean;
  result: AutoCalibrationResult;
}

export interface SourceDebugInfo {
  kind: 'camera' | 'file' | 'none';
  label: string;
  videoWidth: number;
  videoHeight: number;
  trackSettings: MediaTrackSettings | null;
  constraintsUsed: string | null;
}

export interface AppDebugHooks {
  onFrame?(info: FrameDebugInfo): void;
  drawOverlay?(ctx: CanvasRenderingContext2D, view: OverlayView): void;
  onCalibration?(info: CalibrationDebugInfo): void;
  onSource?(info: SourceDebugInfo): void;
  onSplit?(m: SplitMeasurement): void;
  onBackgroundCapture?(ok: boolean): void;
}

export interface AppOptions {
  storageKey?: string;
  /** Ouvre la caméra au chargement (page principale) */
  autoStartCamera?: boolean;
  /** Message d'accueil quand la caméra est active */
  cameraHint?: string;
  debug?: AppDebugHooks;
}

export interface TimerApp {
  readonly video: HTMLVideoElement;
  readonly tracker: SplitTracker;
  startCamera(silentIfBlocked?: boolean): Promise<void>;
  loadVideoFile(file: File, opts?: { autoplay?: boolean; loop?: boolean }): Promise<void>;
  stopSource(): void;
  /** Traite l'image actuellement affichée avec l'horodatage donné (pas à pas d'une vidéo en pause) */
  processCurrentFrame(t: number): void;
  runAutoCalibrate(): Promise<void>;
  captureBackground(): void;
  redraw(): void;
  getCalibration(): CalibrationPoints;
  getSourceInfo(): SourceDebugInfo;
  isFileMode(): boolean;
  showHint(text: string, durationMs?: number): void;
  resetRun(): void;
}

const MARKER_META: Record<CalibrationKey, { label: string; color: string; isCross: boolean }> = {
  backCenter: { label: 'Back', color: '#22d3ee', isCross: false },
  hogCenter: { label: 'Hog', color: '#ef4444', isCross: false },
  houseLeft: { label: 'Maison G', color: '#facc15', isCross: true },
  houseRight: { label: 'Maison D', color: '#facc15', isCross: true },
};

function byId<T extends HTMLElement>(id: string): T {
  const el = document.getElementById(id);
  if (!el) throw new Error(`élément #${id} manquant`);
  return el as T;
}

export function startTimerApp(options: AppOptions = {}): TimerApp {
  const storageKey = options.storageKey ?? 'cst:calibration:v1';
  const dbg = options.debug ?? null;

  const video = byId<HTMLVideoElement>('video');
  const overlay = byId<HTMLCanvasElement>('overlay');
  const overlayCtx = overlay.getContext('2d')!;

  const statusDot = byId<HTMLSpanElement>('statusDot');
  const statusText = byId<HTMLSpanElement>('statusText');
  const fpsPill = byId<HTMLDivElement>('fpsPill');
  const timerCard = byId<HTMLDivElement>('timerCard');
  const timerValue = byId<HTMLDivElement>('timerValue');
  const timerSub = byId<HTMLDivElement>('timerSub');
  const historyStrip = byId<HTMLDivElement>('historyStrip');
  const hintBanner = byId<HTMLDivElement>('hintBanner');

  const btnCamera = byId<HTMLButtonElement>('btnCamera');
  const btnAutoCal = byId<HTMLButtonElement>('btnAutoCal');
  const btnBgCapture = byId<HTMLButtonElement>('btnBgCapture');
  const btnToggleCal = byId<HTMLButtonElement>('btnToggleCal');

  const procCanvas = document.createElement('canvas');
  const procCtx = procCanvas.getContext('2d', { willReadFrequently: true })!;
  // Recadrages en pleine résolution autour des lignes (suivi fin de la pierre)
  const hdCanvas = document.createElement('canvas');
  const hdCtx = hdCanvas.getContext('2d', { willReadFrequently: true })!;
  const calibCanvas = document.createElement('canvas');
  const calibCtx = calibCanvas.getContext('2d', { willReadFrequently: true })!;

  const tracker = new SplitTracker();
  let calibration: CalibrationPoints = loadCalibration();
  tracker.setCalibration(calibration);

  let editCalibration = true;
  let draggingKey: CalibrationKey | null = null;
  let dragPointerPos: Point2D | null = null;
  let activeStream: MediaStream | null = null;
  let constraintsUsed: string | null = null;
  let fileUrl: string | null = null;
  let fileLabel = '';
  let isVideoFileMode = false;
  let runningLoopId = 0;

  let lastDetection: StoneDetection | null = null;
  let lastFrameMediaTime = -1;
  let fpsFrameCount = 0;
  let fpsLastReset = performance.now();
  let hintTimer: number | null = null;
  const history: SplitMeasurement[] = [];

  // Mesure du temps de lecture des recadrages HD (debug uniquement)
  let hdReadMs = 0;
  let hdReadCount = 0;
  let hdReadPixels = 0;

  function loadCalibration(): CalibrationPoints {
    try {
      const raw = localStorage.getItem(storageKey);
      if (!raw) return createDefaultCalibration();
      const parsed = JSON.parse(raw) as CalibrationPoints;
      if (
        parsed.backCenter &&
        parsed.hogCenter &&
        parsed.houseLeft &&
        parsed.houseRight &&
        buildSheetHomography(parsed)
      ) {
        return parsed;
      }
    } catch {
      // Ignore storage errors
    }
    return createDefaultCalibration();
  }

  function saveCalibration(cal: CalibrationPoints): void {
    try {
      localStorage.setItem(storageKey, JSON.stringify(cal));
    } catch {
      // Ignore storage errors
    }
  }

  function showHint(text: string, durationMs = 3500): void {
    hintBanner.textContent = text;
    hintBanner.hidden = false;
    if (hintTimer !== null) window.clearTimeout(hintTimer);
    hintTimer = window.setTimeout(() => {
      hintBanner.hidden = true;
      hintTimer = null;
    }, durationMs);
  }

  /** Calcule le rectangle réel occupé par la vidéo (object-fit: contain) dans le canvas. */
  function getVideoRect(): VideoRect {
    const cw = overlay.clientWidth;
    const ch = overlay.clientHeight;
    const vw = video.videoWidth || 16;
    const vh = video.videoHeight || 9;
    const videoAspect = vw / vh;
    const boxAspect = cw / ch;

    if (videoAspect > boxAspect) {
      const width = cw;
      const height = cw / videoAspect;
      return { x: 0, y: (ch - height) * 0.5, width, height };
    }
    const height = ch;
    const width = ch * videoAspect;
    return { x: (cw - width) * 0.5, y: 0, width, height };
  }

  function resizeOverlay(): void {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const cw = overlay.clientWidth;
    const ch = overlay.clientHeight;
    if (overlay.width !== Math.round(cw * dpr) || overlay.height !== Math.round(ch * dpr)) {
      overlay.width = Math.round(cw * dpr);
      overlay.height = Math.round(ch * dpr);
    }
    overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }

  function captureWorkFrame(): ImageData | null {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return null;

    const scale = PROCESS_LONG_SIDE / Math.max(vw, vh);
    const w = Math.max(64, Math.round(vw * scale));
    const h = Math.max(64, Math.round(vh * scale));
    if (procCanvas.width !== w || procCanvas.height !== h) {
      procCanvas.width = w;
      procCanvas.height = h;
    }
    procCtx.drawImage(video, 0, 0, w, h);
    return procCtx.getImageData(0, 0, w, h);
  }

  function readHdRegion(x: number, y: number, w: number, h: number, outW: number, outH: number): Uint8ClampedArray | null {
    if (!video.videoWidth || w <= 0 || h <= 0 || outW <= 0 || outH <= 0) return null;
    if (hdCanvas.width !== outW || hdCanvas.height !== outH) {
      hdCanvas.width = outW;
      hdCanvas.height = outH;
    }
    hdCtx.imageSmoothingEnabled = true;
    hdCtx.imageSmoothingQuality = 'high';
    try {
      hdCtx.drawImage(video, x, y, w, h, 0, 0, outW, outH);
      return hdCtx.getImageData(0, 0, outW, outH).data;
    } catch {
      return null;
    }
  }

  /** Accès à l'image vidéo native (pleine résolution) pour le suivi fin autour des lignes. */
  const hdFrameSource: HdFrameSource = {
    get width() {
      return video.videoWidth;
    },
    get height() {
      return video.videoHeight;
    },
    getRegion: dbg
      ? (x, y, w, h, outW, outH) => {
          const t0 = performance.now();
          const data = readHdRegion(x, y, w, h, outW, outH);
          hdReadMs += performance.now() - t0;
          hdReadCount++;
          hdReadPixels += outW * outH;
          return data;
        }
      : readHdRegion,
  };

  function updateStatusUi(state: string, liveElapsedSec: number | null): void {
    statusDot.className = 'status-dot';
    timerCard.classList.remove('timing');

    if (state === 'READY') {
      statusDot.classList.add('ready');
      statusText.textContent = 'Prêt — en attente de la pierre';
      if (history.length === 0) {
        timerValue.textContent = '--.--';
        timerSub.textContent = 'Franchissement back → hog';
      }
    } else if (state === 'TIMING') {
      statusDot.classList.add('timing');
      statusText.textContent = 'Chronométrage en cours…';
      timerCard.classList.add('timing');
      if (liveElapsedSec !== null) {
        timerValue.textContent = liveElapsedSec.toFixed(2);
        timerSub.textContent = 'Pierre en glisse';
      }
    } else if (state === 'COOLDOWN') {
      statusDot.classList.add('cooldown');
      statusText.textContent = 'Temps mesuré — réarmement auto';
    } else if (state === 'NO_ICE') {
      statusText.textContent = 'Glace non reconnue — cadrez la piste et calibrez';
    } else {
      statusText.textContent = 'Capture de la glace vide requise';
    }
  }

  function recordSplit(m: SplitMeasurement): void {
    history.unshift(m);
    if (history.length > 6) history.pop();

    timerValue.textContent = `${m.splitSec.toFixed(2)}`;
    timerSub.textContent = `Lancer #${m.id} · ${m.avgSpeedMps.toFixed(2)} m/s`;
    timerCard.classList.remove('flash');
    void timerCard.offsetWidth;
    timerCard.classList.add('flash');
    window.setTimeout(() => timerCard.classList.remove('flash'), 650);

    historyStrip.innerHTML = history
      .map((item) => `<span class="history-chip">#${item.id} ${item.splitSec.toFixed(2)} s</span>`)
      .join('');
    dbg?.onSplit?.(m);
  }

  function drawOverlay(): void {
    resizeOverlay();
    const cw = overlay.clientWidth;
    const ch = overlay.clientHeight;
    overlayCtx.clearRect(0, 0, cw, ch);

    if (!video.videoWidth || !video.videoHeight) return;
    const rect = getVideoRect();
    const scaledCal = scaleCalibration(calibration, rect.width, rect.height);
    const shiftedCal: CalibrationPoints = {
      backCenter: { x: rect.x + scaledCal.backCenter.x, y: rect.y + scaledCal.backCenter.y },
      hogCenter: { x: rect.x + scaledCal.hogCenter.x, y: rect.y + scaledCal.hogCenter.y },
      houseLeft: { x: rect.x + scaledCal.houseLeft.x, y: rect.y + scaledCal.houseLeft.y },
      houseRight: { x: rect.x + scaledCal.houseRight.x, y: rect.y + scaledCal.houseRight.y },
    };
    const homography = buildSheetHomography(shiftedCal);

    if (homography) {
      const hw = SHEET_CONSTANTS.SHEET_HALF_WIDTH_M;

      const strokePolyline = (pts: Point2D[], color: string, widthPx: number, dashed = false) => {
        if (pts.length < 2) return;
        overlayCtx.save();
        overlayCtx.strokeStyle = color;
        overlayCtx.lineWidth = widthPx;
        if (dashed) overlayCtx.setLineDash([6, 6]);
        overlayCtx.beginPath();
        overlayCtx.moveTo(pts[0].x, pts[0].y);
        for (let i = 1; i < pts.length; i++) {
          overlayCtx.lineTo(pts[i].x, pts[i].y);
        }
        overlayCtx.stroke();
        overlayCtx.restore();
      };

      // Cercles de la maison (aide visuelle immédiate pour aligner la calibration)
      strokePolyline(projectSheetCircle(homography, SHEET_CONSTANTS.HOUSE_RADIUS_M), 'rgba(250, 204, 21, 0.55)', 1.5);
      strokePolyline(projectSheetCircle(homography, SHEET_CONSTANTS.EIGHT_FOOT_RADIUS_M), 'rgba(255, 255, 255, 0.35)', 1);
      strokePolyline(projectSheetCircle(homography, SHEET_CONSTANTS.FOUR_FOOT_RADIUS_M), 'rgba(56, 189, 248, 0.45)', 1);

      // Ligne centrale et tee line
      strokePolyline(
        projectSheetPolyline(homography, [
          { x: 0, y: -3.2 },
          { x: 0, y: 7.4 },
        ]),
        'rgba(255, 255, 255, 0.45)',
        1.5,
        true,
      );
      strokePolyline(
        projectSheetPolyline(homography, [
          { x: -hw, y: SHEET_CONSTANTS.Y_TEE_M },
          { x: hw, y: SHEET_CONSTANTS.Y_TEE_M },
        ]),
        'rgba(255, 255, 255, 0.4)',
        1.5,
        true,
      );

      // Back line (cyan) et Hog line (rouge)
      strokePolyline(
        projectSheetPolyline(homography, [
          { x: -hw, y: SHEET_CONSTANTS.Y_BACK_M },
          { x: hw, y: SHEET_CONSTANTS.Y_BACK_M },
        ]),
        '#22d3ee',
        3,
      );
      strokePolyline(
        projectSheetPolyline(homography, [
          { x: -hw, y: SHEET_CONSTANTS.Y_HOG_M },
          { x: hw, y: SHEET_CONSTANTS.Y_HOG_M },
        ]),
        '#ef4444',
        3.5,
      );
    }

    // Overlays de diagnostic (page de debug) sous les poignées de calibration
    if (dbg?.drawOverlay) {
      overlayCtx.save();
      dbg.drawOverlay(overlayCtx, {
        rect,
        videoWidth: video.videoWidth,
        videoHeight: video.videoHeight,
        homography,
        calibration,
      });
      overlayCtx.restore();
    }

    // Pierre détectée en temps réel
    if (lastDetection) {
      const px = rect.x + lastDetection.imageX * rect.width;
      const py = rect.y + lastDetection.imageY * rect.height;
      overlayCtx.save();
      overlayCtx.strokeStyle = '#22c55e';
      overlayCtx.fillStyle = 'rgba(34, 197, 94, 0.25)';
      overlayCtx.lineWidth = 2.5;
      overlayCtx.beginPath();
      overlayCtx.arc(px, py, 10, 0, Math.PI * 2);
      overlayCtx.fill();
      overlayCtx.stroke();
      overlayCtx.restore();
    }

    // Poignées de calibration (glisser-déposer)
    if (editCalibration) {
      (Object.keys(MARKER_META) as CalibrationKey[]).forEach((key) => {
        const p = shiftedCal[key];
        const meta = MARKER_META[key];
        const active = draggingKey === key;

        overlayCtx.save();
        overlayCtx.strokeStyle = meta.color;
        overlayCtx.fillStyle = active ? meta.color : 'rgba(8, 13, 24, 0.72)';
        overlayCtx.lineWidth = active ? 3 : 2.2;

        if (meta.isCross) {
          const arm = active ? 13 : 10;
          overlayCtx.beginPath();
          overlayCtx.moveTo(p.x - arm, p.y - arm);
          overlayCtx.lineTo(p.x + arm, p.y + arm);
          overlayCtx.moveTo(p.x + arm, p.y - arm);
          overlayCtx.lineTo(p.x - arm, p.y + arm);
          overlayCtx.stroke();
        } else {
          overlayCtx.beginPath();
          overlayCtx.arc(p.x, p.y, active ? 11 : 8, 0, Math.PI * 2);
          overlayCtx.fill();
          overlayCtx.stroke();
        }

        overlayCtx.font = '600 11px -apple-system, sans-serif';
        overlayCtx.fillStyle = '#ffffff';
        overlayCtx.strokeStyle = 'rgba(0,0,0,0.8)';
        overlayCtx.lineWidth = 3;
        overlayCtx.strokeText(meta.label, p.x + 12, p.y - 10);
        overlayCtx.fillText(meta.label, p.x + 12, p.y - 10);
        overlayCtx.restore();
      });
    }

    // Loupe de précision au-dessus du doigt pendant le glisser-déposer
    if (draggingKey && dragPointerPos) {
      drawMagnifier(shiftedCal[draggingKey], rect);
    }
  }

  function drawMagnifier(target: Point2D, rect: VideoRect): void {
    const radius = 56;
    const zoom = 2.8;
    const loupeX = Math.min(Math.max(target.x, radius + 14), overlay.clientWidth - radius - 14);
    const loupeY = target.y > radius * 2 + 40 ? target.y - radius - 34 : target.y + radius + 34;

    const normX = (target.x - rect.x) / rect.width;
    const normY = (target.y - rect.y) / rect.height;
    const srcX = normX * video.videoWidth;
    const srcY = normY * video.videoHeight;
    const srcHalfW = (radius / zoom) * (video.videoWidth / rect.width);
    const srcHalfH = (radius / zoom) * (video.videoHeight / rect.height);

    overlayCtx.save();
    overlayCtx.beginPath();
    overlayCtx.arc(loupeX, loupeY, radius, 0, Math.PI * 2);
    overlayCtx.clip();

    overlayCtx.fillStyle = '#000';
    overlayCtx.fillRect(loupeX - radius, loupeY - radius, radius * 2, radius * 2);
    overlayCtx.drawImage(
      video,
      srcX - srcHalfW,
      srcY - srcHalfH,
      srcHalfW * 2,
      srcHalfH * 2,
      loupeX - radius,
      loupeY - radius,
      radius * 2,
      radius * 2,
    );

    // Réticule central dans la loupe
    overlayCtx.strokeStyle = '#facc15';
    overlayCtx.lineWidth = 1.5;
    overlayCtx.beginPath();
    overlayCtx.moveTo(loupeX - 16, loupeY);
    overlayCtx.lineTo(loupeX + 16, loupeY);
    overlayCtx.moveTo(loupeX, loupeY - 16);
    overlayCtx.lineTo(loupeX, loupeY + 16);
    overlayCtx.stroke();
    overlayCtx.restore();

    overlayCtx.save();
    overlayCtx.strokeStyle = '#ffffff';
    overlayCtx.lineWidth = 2.5;
    overlayCtx.beginPath();
    overlayCtx.arc(loupeX, loupeY, radius, 0, Math.PI * 2);
    overlayCtx.stroke();
    overlayCtx.restore();
  }

  function onVideoFrame(mediaTimeSec: number, meta: VideoFrameCallbackMetadata | null = null): void {
    // Détection d'un retour en arrière (boucle vidéo) pour réinitialiser proprement
    if (lastFrameMediaTime >= 0 && mediaTimeSec < lastFrameMediaTime - 0.1) {
      tracker.resetRunState();
    }
    lastFrameMediaTime = mediaTimeSec;

    fpsFrameCount++;
    const now = performance.now();
    if (now - fpsLastReset >= 1000) {
      const fps = Math.round((fpsFrameCount * 1000) / (now - fpsLastReset));
      fpsPill.textContent = `${fps} fps`;
      fpsFrameCount = 0;
      fpsLastReset = now;
    }

    if (!dbg) {
      const frame = captureWorkFrame();
      if (frame) {
        const res = tracker.processFrame(frame.data, frame.width, frame.height, mediaTimeSec, hdFrameSource);
        lastDetection = res.detection;
        if (res.completedSplit) {
          recordSplit(res.completedSplit);
        }
        updateStatusUi(res.state, res.liveElapsedSec);
      }
      drawOverlay();
      return;
    }

    // Page de debug : mêmes étapes, chronométrées
    hdReadMs = 0;
    hdReadCount = 0;
    hdReadPixels = 0;
    const t0 = performance.now();
    const frame = captureWorkFrame();
    const t1 = performance.now();
    let res: FrameProcessResult | null = null;
    if (frame) {
      res = tracker.processFrame(frame.data, frame.width, frame.height, mediaTimeSec, hdFrameSource);
      lastDetection = res.detection;
      if (res.completedSplit) {
        recordSplit(res.completedSplit);
      }
      updateStatusUi(res.state, res.liveElapsedSec);
    }
    const t2 = performance.now();
    drawOverlay();
    const t3 = performance.now();
    if (res && frame) {
      dbg.onFrame?.({
        t: mediaTimeSec,
        nowMs: t0,
        mediaTime: meta ? meta.mediaTime : isVideoFileMode ? video.currentTime : null,
        presentedFrames: meta ? meta.presentedFrames : null,
        grabMs: t1 - t0,
        trackMs: t2 - t1,
        hdReadMs,
        hdReadCount,
        hdReadPixels,
        overlayMs: t3 - t2,
        totalMs: t3 - t0,
        procWidth: frame.width,
        procHeight: frame.height,
        result: res,
      });
    }
  }

  function startFrameLoop(): void {
    const myLoopId = ++runningLoopId;
    lastFrameMediaTime = -1;

    const hasRVFC = 'requestVideoFrameCallback' in HTMLVideoElement.prototype;
    if (hasRVFC) {
      const step = (nowMs: number, meta: VideoFrameCallbackMetadata) => {
        if (myLoopId !== runningLoopId) return;
        if (!video.paused && !video.ended && video.readyState >= 2) {
          const t = isVideoFileMode ? meta.mediaTime : nowMs / 1000;
          onVideoFrame(t, meta);
        } else {
          drawOverlay();
        }
        video.requestVideoFrameCallback(step);
      };
      video.requestVideoFrameCallback(step);
    } else {
      const step = () => {
        if (myLoopId !== runningLoopId) return;
        if (!video.paused && !video.ended && video.readyState >= 2) {
          const t = isVideoFileMode ? video.currentTime : performance.now() / 1000;
          onVideoFrame(t);
        } else {
          drawOverlay();
        }
        requestAnimationFrame(step);
      };
      requestAnimationFrame(step);
    }
  }

  function getSourceInfo(): SourceDebugInfo {
    const track = activeStream?.getVideoTracks()[0] ?? null;
    let settings: MediaTrackSettings | null = null;
    try {
      settings = track ? track.getSettings() : null;
    } catch {
      settings = null;
    }
    return {
      kind: activeStream ? 'camera' : isVideoFileMode ? 'file' : 'none',
      label: activeStream ? track?.label ?? 'caméra' : isVideoFileMode ? fileLabel : '',
      videoWidth: video.videoWidth,
      videoHeight: video.videoHeight,
      trackSettings: settings,
      constraintsUsed: activeStream ? constraintsUsed : null,
    };
  }

  function stopCurrentSource(): void {
    runningLoopId++;
    if (activeStream) {
      activeStream.getTracks().forEach((t) => t.stop());
      activeStream = null;
    }
    if (fileUrl) {
      URL.revokeObjectURL(fileUrl);
      fileUrl = null;
    }
    video.pause();
    video.srcObject = null;
    if (video.hasAttribute('src')) {
      video.removeAttribute('src');
      video.load();
    }
  }

  async function openCameraStream(): Promise<MediaStream> {
    if (!navigator.mediaDevices || typeof navigator.mediaDevices.getUserMedia !== 'function') {
      throw new Error(
        window.isSecureContext ? 'API caméra non disponible dans ce navigateur' : 'HTTPS requis pour ouvrir la caméra',
      );
    }

    // Les navigateurs mobiles évaluent width/height dans le repère natif du capteur (paysage),
    // puis tournent l'image selon l'orientation de l'écran. Demander un format « portrait »
    // (ex. 1280x1920) poussait Chrome à recadrer le capteur : on obtenait une image paysage
    // amputée du haut et du bas. On demande donc le format natif 4:3 du capteur, sans
    // recadrage ni rééchantillonnage (resizeMode: 'none'), pour garder tout le champ de vision.
    const fullSensorVideo = {
      facingMode: { ideal: 'environment' },
      frameRate: { ideal: 60 },
      width: { ideal: 1920 },
      height: { ideal: 1440 },
      resizeMode: 'none',
    } as MediaTrackConstraints;

    const attempts: Array<{ label: string; constraints: MediaStreamConstraints }> = [
      { label: 'capteur complet 1920x1440 @60, resizeMode none', constraints: { audio: false, video: fullSensorVideo } },
      { label: 'caméra arrière (repli)', constraints: { audio: false, video: { facingMode: { ideal: 'environment' } } } },
      { label: 'caméra quelconque (repli)', constraints: { audio: false, video: true } },
    ];

    let lastErr: unknown;
    for (const attempt of attempts) {
      try {
        const stream = await navigator.mediaDevices.getUserMedia(attempt.constraints);
        constraintsUsed = attempt.label;
        return stream;
      } catch (err) {
        lastErr = err;
        const name = err instanceof DOMException ? err.name : '';
        // Si l'utilisateur refuse la permission ou aucune caméra n'existe, inutile de réessayer
        if (name === 'NotAllowedError' || name === 'NotFoundError' || name === 'SecurityError') {
          throw err;
        }
      }
    }
    throw lastErr ?? new Error('caméra indisponible');
  }

  function waitForVideoMetadata(el: HTMLVideoElement): Promise<void> {
    if (el.readyState >= 1 && el.videoWidth > 0) return Promise.resolve();
    return new Promise((resolve) => {
      const done = () => {
        el.removeEventListener('loadedmetadata', done);
        resolve();
      };
      el.addEventListener('loadedmetadata', done, { once: true });
      window.setTimeout(done, 1500);
    });
  }

  async function startCamera(silentIfBlocked = false): Promise<void> {
    stopCurrentSource();
    isVideoFileMode = false;
    statusText.textContent = 'Ouverture de la caméra…';
    try {
      const stream = await openCameraStream();
      activeStream = stream;
      video.muted = true;
      video.playsInline = true;
      video.autoplay = true;
      video.loop = false;
      video.srcObject = stream;
      await waitForVideoMetadata(video);
      await video.play();
      tracker.resetRunState();
      startFrameLoop();
      showHint(options.cameraHint ?? 'Caméra active : cliquez Auto-calibrer ou ajustez les 4 repères, puis Glace vide.');
      dbg?.onSource?.(getSourceInfo());
    } catch (err) {
      const errName = err instanceof DOMException ? err.name : '';
      const errMsg = err instanceof Error ? err.message : 'accès caméra refusé';
      if (silentIfBlocked && (errName === 'NotAllowedError' || errName === 'AbortError')) {
        statusText.textContent = 'Appuyez sur Caméra pour démarrer';
        return;
      }
      const detail = errName ? `${errName} — ${errMsg}` : errMsg;
      statusText.textContent = `Caméra bloquée (${errName || 'erreur'})`;
      showHint(`Impossible d'ouvrir la caméra : ${detail}`, 9000);
    }
  }

  async function loadVideoFile(file: File, opts: { autoplay?: boolean; loop?: boolean } = {}): Promise<void> {
    stopCurrentSource();
    isVideoFileMode = true;
    fileLabel = file.name;
    fileUrl = URL.createObjectURL(file);
    video.muted = true;
    video.playsInline = true;
    video.autoplay = false;
    video.loop = opts.loop ?? false;
    video.src = fileUrl;
    await waitForVideoMetadata(video);
    tracker.resetRunState();
    startFrameLoop();
    if (opts.autoplay ?? true) {
      await video.play();
    }
    dbg?.onSource?.(getSourceInfo());
    showHint('Vidéo chargée : lancez Auto-calibrer ou déplacez les 4 repères sur la glace.');
  }

  /** Image pleine définition réduite à ~960 px de grand côté (jamais agrandie) pour la calibration. */
  function captureCalibFrame(): ImageData | null {
    const vw = video.videoWidth;
    const vh = video.videoHeight;
    if (!vw || !vh) return null;
    const scale = Math.min(1, RING_CALIBRATION_LONG_SIDE / Math.max(vw, vh));
    const w = Math.max(64, Math.round(vw * scale));
    const h = Math.max(64, Math.round(vh * scale));
    if (calibCanvas.width !== w || calibCanvas.height !== h) {
      calibCanvas.width = w;
      calibCanvas.height = h;
    }
    calibCtx.drawImage(video, 0, 0, w, h);
    return calibCtx.getImageData(0, 0, w, h);
  }

  interface CalibAnalysis {
    result: RingFrameResult | null;
    computeMs: number;
    thread: 'worker' | 'main';
  }

  let calibWorker: Worker | null | undefined;
  let calibRequestId = 0;
  const calibPending = new Map<number, { frame: ImageData; resolve: (r: CalibAnalysis) => void }>();
  let calibRunning = false;

  function analyzeOnMainThread(frame: ImageData): Promise<CalibAnalysis> {
    return new Promise((resolve) => {
      window.setTimeout(() => {
        const t0 = performance.now();
        let result: RingFrameResult | null = null;
        try {
          result = calibrateFrameRings(frame.data, frame.width, frame.height);
        } catch {
          result = null;
        }
        resolve({ result, computeMs: performance.now() - t0, thread: 'main' });
      }, 0);
    });
  }

  function getCalibWorker(): Worker | null {
    if (calibWorker !== undefined) return calibWorker;
    try {
      const w = new Worker(new URL('./calibrationWorker.ts', import.meta.url), { type: 'module' });
      w.onmessage = (ev: MessageEvent<{ id: number; result: RingFrameResult | null; ms?: number }>) => {
        const job = calibPending.get(ev.data.id);
        if (!job) return;
        calibPending.delete(ev.data.id);
        job.resolve({ result: ev.data.result, computeMs: ev.data.ms ?? NaN, thread: 'worker' });
      };
      w.onerror = () => {
        // Worker indisponible : on termine les analyses en cours sur le fil principal
        calibWorker = null;
        w.terminate();
        const jobs = [...calibPending.values()];
        calibPending.clear();
        jobs.forEach((job) => void analyzeOnMainThread(job.frame).then(job.resolve));
      };
      calibWorker = w;
    } catch {
      calibWorker = null;
    }
    return calibWorker;
  }

  function analyzeCalibFrame(frame: ImageData): Promise<CalibAnalysis> {
    const worker = getCalibWorker();
    if (!worker) return analyzeOnMainThread(frame);
    return new Promise((resolve) => {
      const id = ++calibRequestId;
      calibPending.set(id, { frame, resolve });
      // Le worker reçoit une copie (la copie locale reste disponible pour un repli sur le fil principal)
      worker.postMessage({ id, data: frame.data.buffer, width: frame.width, height: frame.height });
    });
  }

  /**
   * Auto-calibration : quelques images sur ~2,5 s, chacune analysée (anneaux, hog line, ligne centrale)
   * hors du fil principal, puis fusion par médiane. Repli sur l'ancienne détection si la glace n'est pas reconnue.
   */
  async function runAutoCalibrate(): Promise<void> {
    if (calibRunning) return;
    if (!captureWorkFrame()) {
      showHint('Démarrez d’abord la caméra ou chargez une vidéo.');
      return;
    }
    calibRunning = true;
    btnAutoCal.disabled = true;
    showHint('Calibration en cours : gardez le téléphone immobile…', 4000);
    const tStart = performance.now();
    try {
      const jobs: Array<Promise<CalibAnalysis>> = [];
      const frameDebug: Array<Promise<CalibrationFrameDebug>> = [];
      for (let k = 0; k < CALIB_FRAMES; k++) {
        if (k > 0) await new Promise((r) => window.setTimeout(r, CALIB_INTERVAL_MS));
        const tc = performance.now();
        const frame = captureCalibFrame();
        if (!frame) break;
        const captureMs = performance.now() - tc;
        const job = analyzeCalibFrame(frame);
        jobs.push(job);
        if (dbg) {
          const w = frame.width;
          const h = frame.height;
          const tSent = performance.now();
          frameDebug.push(
            job.then((a) => ({
              captureMs,
              computeMs: a.computeMs,
              roundTripMs: performance.now() - tSent,
              thread: a.thread,
              width: w,
              height: h,
              confidence: a.result ? a.result.confidence : null,
              centerLine: a.result ? a.result.centerLine : null,
              houseMask: a.result ? a.result.houseMask : null,
            })),
          );
        }
      }
      const analyses = await Promise.all(jobs);
      const fused = fuseRingResults(analyses.map((a) => a.result));
      let result = fused;
      const fallbackUsed = !result || result.confidence < RING_MIN_CONFIDENCE;
      if (!result || result.confidence < RING_MIN_CONFIDENCE) {
        const small = captureWorkFrame();
        result = legacyFallback(small ? { data: small.data, width: small.width, height: small.height } : undefined);
      }
      calibration = result.points;
      tracker.setCalibration(calibration);
      saveCalibration(calibration);
      editCalibration = true;
      btnToggleCal.classList.add('active');
      drawOverlay();
      showHint(result.message, 5000);
      if (dbg?.onCalibration) {
        const frames = await Promise.all(frameDebug);
        dbg.onCalibration({
          totalMs: performance.now() - tStart,
          frames,
          fused: fused
            ? {
                confidence: fused.confidence,
                method: fused.method,
                framesUsed: fused.framesUsed,
                cameraMoved: fused.cameraMoved,
              }
            : null,
          fallbackUsed,
          result,
        });
      }
    } finally {
      calibRunning = false;
      btnAutoCal.disabled = false;
    }
  }

  function captureBackgroundNow(): void {
    const frame = captureWorkFrame();
    if (!frame) {
      showHint('Aucune image disponible.');
      return;
    }
    tracker.captureBackground(frame.data, frame.width, frame.height);
    const ok = tracker.getState() !== 'NO_ICE';
    dbg?.onBackgroundCapture?.(ok);
    if (!ok) {
      showHint('Pas de glace reconnue entre les repères : cadrez la piste puis recalibrez.', 4000);
      return;
    }
    showHint('Glace vide enregistrée : le chronomètre est armé.', 2500);
  }

  // Interactions glisser-déposer pour les 4 repères
  function clientToVideoNorm(clientX: number, clientY: number): Point2D {
    const bounds = overlay.getBoundingClientRect();
    const rect = getVideoRect();
    const x = (clientX - bounds.left - rect.x) / rect.width;
    const y = (clientY - bounds.top - rect.y) / rect.height;
    return {
      x: Math.min(0.99, Math.max(0.01, x)),
      y: Math.min(0.99, Math.max(0.01, y)),
    };
  }

  function findNearestMarker(clientX: number, clientY: number): CalibrationKey | null {
    const bounds = overlay.getBoundingClientRect();
    const rect = getVideoRect();
    const px = clientX - bounds.left;
    const py = clientY - bounds.top;

    let bestKey: CalibrationKey | null = null;
    let bestDist = 42; // rayon généreux pour le doigt sur mobile

    (Object.keys(MARKER_META) as CalibrationKey[]).forEach((key) => {
      const mx = rect.x + calibration[key].x * rect.width;
      const my = rect.y + calibration[key].y * rect.height;
      const d = Math.hypot(px - mx, py - my);
      if (d < bestDist) {
        bestDist = d;
        bestKey = key;
      }
    });

    return bestKey;
  }

  overlay.addEventListener('pointerdown', (e) => {
    if (!editCalibration || !video.videoWidth) return;
    const hit = findNearestMarker(e.clientX, e.clientY);
    if (!hit) return;
    draggingKey = hit;
    dragPointerPos = { x: e.clientX, y: e.clientY };
    overlay.setPointerCapture(e.pointerId);
    drawOverlay();
  });

  overlay.addEventListener('pointermove', (e) => {
    if (!draggingKey) return;
    dragPointerPos = { x: e.clientX, y: e.clientY };
    const nextPos = clientToVideoNorm(e.clientX, e.clientY);
    const candidate: CalibrationPoints = { ...calibration, [draggingKey]: nextPos };
    if (buildSheetHomography(candidate)) {
      calibration = candidate;
      tracker.setCalibration(calibration);
    }
    drawOverlay();
  });

  const endDrag = () => {
    if (!draggingKey) return;
    draggingKey = null;
    dragPointerPos = null;
    saveCalibration(calibration);
    drawOverlay();
  };

  overlay.addEventListener('pointerup', endDrag);
  overlay.addEventListener('pointercancel', endDrag);

  btnCamera.addEventListener('click', () => {
    void startCamera();
  });

  btnAutoCal.addEventListener('click', () => {
    void runAutoCalibrate();
  });
  btnBgCapture.addEventListener('click', captureBackgroundNow);

  btnToggleCal.classList.add('active');
  btnToggleCal.addEventListener('click', () => {
    editCalibration = !editCalibration;
    btnToggleCal.classList.toggle('active', editCalibration);
    showHint(editCalibration ? 'Repères déverrouillés' : 'Repères verrouillés', 1800);
    drawOverlay();
  });

  window.addEventListener('resize', drawOverlay);
  // Quand le téléphone pivote, le flux caméra change de dimensions (paysage <-> portrait) :
  // on redessine les repères sur le nouveau rectangle vidéo.
  video.addEventListener('resize', drawOverlay);
  window.addEventListener('orientationchange', () => {
    window.setTimeout(drawOverlay, 150);
  });

  if (options.autoStartCamera) {
    // Tente d'ouvrir la caméra automatiquement dès le chargement de la page
    void startCamera(true);
  }

  return {
    video,
    tracker,
    startCamera,
    loadVideoFile,
    stopSource: stopCurrentSource,
    processCurrentFrame: (t: number) => {
      if (video.readyState >= 2) onVideoFrame(t);
    },
    runAutoCalibrate,
    captureBackground: captureBackgroundNow,
    redraw: drawOverlay,
    getCalibration: () => calibration,
    getSourceInfo,
    isFileMode: () => isVideoFileMode,
    showHint,
    resetRun: () => {
      lastFrameMediaTime = -1;
      tracker.resetRunState();
    },
  };
}
