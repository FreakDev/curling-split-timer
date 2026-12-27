/**
 * Adaptateur « fichier vidéo » de la page de debug : estimation de la cadence native,
 * navigation image par image (déterministe) et contrôle de lecture.
 * Les vidéos ne servent qu'aux tests et réglages : l'application principale chronomètre en direct.
 */

/** Cadences usuelles des téléphones et caméras, pour arrondir l'estimation */
const COMMON_FPS = [24, 25, 29.97, 30, 48, 50, 59.94, 60, 90, 120, 240];

/**
 * Estime la cadence native d'une vidéo à partir des instants média (s) des images présentées
 * (requestVideoFrameCallback). Des images peuvent manquer (traitement lent) : on retient l'écart
 * élémentaire (le plus petit écart fréquent), pas l'écart moyen.
 */
export function estimateFrameRate(mediaTimes: number[]): number | null {
  const deltas: number[] = [];
  for (let i = 1; i < mediaTimes.length; i++) {
    const d = mediaTimes[i] - mediaTimes[i - 1];
    if (d > 1e-4 && d < 0.5) deltas.push(d);
  }
  if (deltas.length < 5) return null;
  deltas.sort((a, b) => a - b);
  const base = deltas[Math.floor(deltas.length * 0.25)];
  const near = deltas.filter((d) => d >= base * 0.6 && d <= base * 1.4);
  const mean = near.reduce((s, d) => s + d, 0) / near.length;
  if (!(mean > 0)) return null;
  const fps = 1 / mean;
  let best: number | null = null;
  for (const c of COMMON_FPS) {
    const err = Math.abs(fps - c) / c;
    if (err < 0.03 && (best === null || err < Math.abs(fps - best) / best)) best = c;
  }
  return best ?? Math.round(fps * 100) / 100;
}

/** Index de l'image affichée à l'instant t (s) pour une cadence donnée. */
export function frameIndexAt(t: number, fps: number): number {
  return Math.max(0, Math.floor(t * fps + 1e-6));
}

/** Instant de recherche (milieu de l'image) pour afficher l'image d'index i sans ambiguïté. */
export function seekTimeForFrame(index: number, fps: number): number {
  return (Math.max(0, index) + 0.5) / fps;
}

/** Horodatage (s) d'une image d'index i (début d'image, comme les tests sur vidéos réelles). */
export function frameTimestamp(index: number, fps: number): number {
  return Math.max(0, index) / fps;
}

/** Sous-ensemble de HTMLVideoElement utilisé par l'adaptateur (permet les tests sans DOM). */
export interface SeekableVideo {
  currentTime: number;
  readonly duration: number;
  readonly paused: boolean;
  playbackRate: number;
  play(): Promise<void>;
  pause(): void;
  addEventListener(type: 'seeked', listener: () => void, options?: { once?: boolean }): void;
  removeEventListener(type: 'seeked', listener: () => void): void;
}

/** Positionne la vidéo à l'instant t et attend que l'image soit prête (événement `seeked`). */
export function seekTo(video: SeekableVideo, t: number, timeoutMs = 4000): Promise<boolean> {
  return new Promise((resolve) => {
    let done = false;
    const finish = (ok: boolean) => {
      if (done) return;
      done = true;
      video.removeEventListener('seeked', onSeeked);
      clearTimeout(timer);
      resolve(ok);
    };
    const onSeeked = () => finish(true);
    const timer = setTimeout(() => finish(false), timeoutMs);
    video.addEventListener('seeked', onSeeked, { once: true });
    video.currentTime = t;
  });
}

export const DEFAULT_VIDEO_FPS = 30;

/** Contrôle d'une vidéo locale : cadence, lecture à vitesse variable, pas à pas. */
export class VideoFileSource {
  private mediaTimes: number[] = [];
  private estimatedFps: number | null = null;
  /** Cadence imposée par l'utilisateur (null = automatique) */
  fpsOverride: number | null = null;

  constructor(readonly video: SeekableVideo) {}

  get fps(): number {
    return this.fpsOverride ?? this.estimatedFps ?? DEFAULT_VIDEO_FPS;
  }

  get fpsIsEstimated(): boolean {
    return this.fpsOverride === null && this.estimatedFps !== null;
  }

  reset(): void {
    this.mediaTimes = [];
    this.estimatedFps = null;
  }

  /** À appeler pour chaque image présentée en lecture (instant média) : affine la cadence estimée. */
  observeMediaTime(t: number): void {
    const last = this.mediaTimes[this.mediaTimes.length - 1];
    if (last !== undefined && t < last) this.mediaTimes = [];
    this.mediaTimes.push(t);
    if (this.mediaTimes.length > 240) this.mediaTimes.shift();
    if (this.mediaTimes.length >= 8 && this.mediaTimes.length % 4 === 0) {
      this.estimatedFps = estimateFrameRate(this.mediaTimes) ?? this.estimatedFps;
    }
  }

  get currentFrame(): number {
    return frameIndexAt(this.video.currentTime, this.fps);
  }

  get frameCount(): number {
    const d = this.video.duration;
    return Number.isFinite(d) && d > 0 ? Math.max(1, Math.floor(d * this.fps)) : 0;
  }

  setRate(rate: number): void {
    this.video.playbackRate = rate;
  }

  /**
   * Avance (ou recule) de `delta` images, vidéo en pause. Retourne l'index et l'horodatage de l'image
   * affichée, ou null si la fin de la vidéo est atteinte ou si la recherche a échoué.
   */
  async step(delta = 1): Promise<{ index: number; timestamp: number } | null> {
    if (!this.video.paused) this.video.pause();
    const fps = this.fps;
    const index = this.currentFrame + delta;
    const count = this.frameCount;
    if (index < 0 || (count > 0 && index >= count)) return null;
    const ok = await seekTo(this.video, seekTimeForFrame(index, fps));
    if (!ok) return null;
    return { index, timestamp: frameTimestamp(index, fps) };
  }

  /** Revient au début de la vidéo (image 0). */
  async rewind(): Promise<boolean> {
    if (!this.video.paused) this.video.pause();
    return seekTo(this.video, seekTimeForFrame(0, this.fps));
  }
}
