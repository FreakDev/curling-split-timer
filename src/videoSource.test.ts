import { describe, expect, it } from 'vitest';
import {
  DEFAULT_VIDEO_FPS,
  estimateFrameRate,
  frameIndexAt,
  frameTimestamp,
  seekTimeForFrame,
  VideoFileSource,
  type SeekableVideo,
} from './videoSource';

/** Faux lecteur vidéo : une recherche déclenche `seeked` de façon asynchrone. */
class FakeVideo implements SeekableVideo {
  private t = 0;
  paused = true;
  playbackRate = 1;
  seeks: number[] = [];
  private listeners = new Set<() => void>();

  constructor(readonly duration: number) {}

  get currentTime(): number {
    return this.t;
  }

  set currentTime(v: number) {
    this.t = Math.min(this.duration, Math.max(0, v));
    this.seeks.push(this.t);
    setTimeout(() => [...this.listeners].forEach((l) => l()), 1);
  }

  play(): Promise<void> {
    this.paused = false;
    return Promise.resolve();
  }

  pause(): void {
    this.paused = true;
  }

  addEventListener(_type: 'seeked', listener: () => void): void {
    this.listeners.add(listener);
  }

  removeEventListener(_type: 'seeked', listener: () => void): void {
    this.listeners.delete(listener);
  }
}

describe('videoSource', () => {
  it('estimates the native frame rate even with skipped frames', () => {
    const times: number[] = [];
    for (let i = 0; i < 90; i++) {
      // une image sur trois sautée (traitement lent)
      if (i % 3 !== 2) times.push(i / 30);
    }
    expect(estimateFrameRate(times)).toBe(30);

    const t60 = Array.from({ length: 40 }, (_, i) => i / 59.94);
    expect(estimateFrameRate(t60)).toBe(59.94);
    expect(estimateFrameRate([0, 0.033])).toBeNull();
  });

  it('maps frame indices and times consistently', () => {
    expect(frameIndexAt(seekTimeForFrame(17, 30), 30)).toBe(17);
    expect(frameIndexAt(frameTimestamp(17, 30), 30)).toBe(17);
    expect(frameIndexAt(0, 60)).toBe(0);
    expect(frameTimestamp(-3, 30)).toBe(0);
  });

  it('steps frame by frame and stops at the end', async () => {
    const v = new FakeVideo(0.2); // 6 images à 30 fps
    const src = new VideoFileSource(v);
    expect(src.fps).toBe(DEFAULT_VIDEO_FPS);
    expect(src.frameCount).toBe(6);

    expect(await src.rewind()).toBe(true);
    expect(src.currentFrame).toBe(0);
    const stamps: number[] = [];
    for (;;) {
      const r = await src.step(1);
      if (!r) break;
      stamps.push(r.index);
      expect(r.timestamp).toBeCloseTo(r.index / 30, 9);
    }
    expect(stamps).toEqual([1, 2, 3, 4, 5]);
    expect(await src.step(-2)).toEqual({ index: 3, timestamp: 0.1 });
  });

  it('learns the frame rate from observed media times and honours overrides', () => {
    const src = new VideoFileSource(new FakeVideo(10));
    for (let i = 0; i < 24; i++) src.observeMediaTime(i / 60);
    expect(src.fps).toBe(60);
    expect(src.fpsIsEstimated).toBe(true);
    src.fpsOverride = 25;
    expect(src.fps).toBe(25);
    expect(src.fpsIsEstimated).toBe(false);
    src.fpsOverride = null;
    src.reset();
    expect(src.fps).toBe(DEFAULT_VIDEO_FPS);
  });
});
