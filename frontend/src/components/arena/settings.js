import { useSyncExternalStore } from 'react';
import { arenaAPI, getKey } from '../../services/arena';

/**
 * The player's choices: battle setup, indicators, sound. They live in the
 * database with the player. Before a name is chosen they only last for this visit.
 */
let current = {};
let unsaved = {};
let loaded = false;
let timer;
const listeners = new Set();
const tell = () => listeners.forEach((f) => f());

/** What the server remembers. Anything changed here since wins. */
export function loadSettings(saved) {
  if (loaded || !saved) return;
  loaded = true;
  current = { ...current, ...saved, ...unsaved };
  tell();
}

/** Forget everything: another player is taking over this browser. */
export function resetSettings() {
  clearTimeout(timer);
  current = {};
  unsaved = {};
  loaded = false;
  tell();
}

/** Sends what changed. A failure keeps it for the next change. */
export async function saveSettings() {
  clearTimeout(timer);
  if (!getKey() || !Object.keys(unsaved).length) return;
  const sending = unsaved;
  unsaved = {};
  try { await arenaAPI.settings(sending); } catch { unsaved = { ...sending, ...unsaved }; }
}

export const getSetting = (name, fallback) => current[name] ?? fallback;
export function setSetting(name, value) {
  current = { ...current, [name]: value };
  unsaved = { ...unsaved, [name]: value };
  tell();
  clearTimeout(timer);
  timer = setTimeout(saveSettings, 600);
}

/** Like useState, but remembered. `fallback` must be a constant. */
export function useSetting(name, fallback) {
  const value = useSyncExternalStore((f) => { listeners.add(f); return () => listeners.delete(f); }, () => getSetting(name, fallback));
  return [value, (next) => setSetting(name, next)];
}
