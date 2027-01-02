import { useEffect, useRef, useState } from 'react';
import { getSetting } from './settings';

export const calm = () => window.matchMedia('(prefers-reduced-motion: reduce)').matches;

/** A number that runs to its new value instead of jumping. */
export function useCounter(value, ms = 350) {
  const [shown, setShown] = useState(value);
  const from = useRef(value);
  useEffect(() => {
    if (calm() || from.current === value) { from.current = value; setShown(value); return; }
    const start = from.current;
    const began = performance.now();
    let frame = requestAnimationFrame(function tick(now) {
      const t = Math.min((now - began) / ms, 1);
      from.current = start + (value - start) * (1 - (1 - t) ** 3);
      setShown(from.current);
      if (t < 1) frame = requestAnimationFrame(tick);
    });
    return () => cancelAnimationFrame(frame);
  }, [value, ms]);
  return shown;
}

// Short tones made in the browser, so there are no sound files to load.
let audio;
const TUNES = { open: [[520, 0]], gain: [[660, 0], [880, 0.09]], loss: [[300, 0], [220, 0.1]], tick: [[440, 0]], go: [[880, 0]], win: [[523, 0], [659, 0.12], [784, 0.24], [1047, 0.36]], lose: [[392, 0], [330, 0.16], [262, 0.32]] };
export function cue(name) {
  if (navigator.vibrate && ['gain', 'loss', 'win', 'lose'].includes(name)) navigator.vibrate(name === 'win' ? [30, 40, 60] : 25);
  if (!getSetting('sound', true)) return;
  try {
    audio ||= new AudioContext();
    if (audio.state === 'suspended') audio.resume();
    TUNES[name].forEach(([hz, at]) => {
      const t = audio.currentTime + at;
      const tone = audio.createOscillator();
      const gain = audio.createGain();
      tone.type = 'triangle';
      tone.frequency.value = hz;
      gain.gain.setValueAtTime(0.0001, t);
      gain.gain.exponentialRampToValueAtTime(0.09, t + 0.012);
      gain.gain.exponentialRampToValueAtTime(0.0001, t + 0.2);
      tone.connect(gain).connect(audio.destination);
      tone.start(t);
      tone.stop(t + 0.22);
    });
  } catch { /* no sound is fine */ }
}
