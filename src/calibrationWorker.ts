/**
 * Worker de calibration : traite les images une par une hors du fil principal (interface fluide).
 * Message reçu : { id, data: ArrayBuffer (RGBA), width, height } ; réponse : { id, result, ms }.
 */
import { calibrateFrameRings } from './ringCalibration';

interface CalibrationRequest {
  id: number;
  data: ArrayBuffer;
  width: number;
  height: number;
}

// Typage minimal de la portée du worker (la configuration TypeScript du projet cible le DOM)
const ctx = self as unknown as {
  onmessage: ((ev: MessageEvent<CalibrationRequest>) => void) | null;
  postMessage: (message: unknown) => void;
};

ctx.onmessage = (ev: MessageEvent<CalibrationRequest>) => {
  const { id, data, width, height } = ev.data;
  const t0 = performance.now();
  let result = null;
  try {
    result = calibrateFrameRings(new Uint8ClampedArray(data), width, height);
  } catch {
    result = null;
  }
  ctx.postMessage({ id, result, ms: performance.now() - t0 });
};
