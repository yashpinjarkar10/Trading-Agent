/**
 * Writes the indicator list for the battle chart to public/indicators:
 * list.json for the search, and the settings and plots of each indicator in
 * small files that load when one is added. Runs before dev and build.
 */
import { existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const out = fileURLToPath(new URL('../public/indicators/', import.meta.url));
const { version } = JSON.parse(readFileSync(new URL('../node_modules/lightweight-charts-indicators/package.json', import.meta.url)));
const stamp = `${version}-1`;
if (existsSync(`${out}version`) && readFileSync(`${out}version`, 'utf8') === stamp) process.exit(0);

const { indicatorRegistry } = await import('lightweight-charts-indicators');
const FILES = 64;
const files = Array.from({ length: FILES }, () => ({}));
// Ones that compare with another symbol can't work: the market is a secret.
const usable = indicatorRegistry.filter((e) => !e.requiredSymbols);
const list = usable.map((e, i) => {
  const { id, name, shortName, category, group, overlay, metadata, inputConfig, plotConfig, hlineConfig, fillConfig, shapeConfig, arrowConfig, defaultInputs, usesVisibleRange } = e;
  files[i % FILES][id] = { id, name, shortName, overlay, metadata, inputConfig, plotConfig, hlineConfig, fillConfig, shapeConfig, arrowConfig, defaultInputs, usesVisibleRange };
  return [id, name, shortName || '', category, group[0], i % FILES];
});
rmSync(out, { recursive: true, force: true });
mkdirSync(out, { recursive: true });
files.forEach((f, i) => writeFileSync(`${out}${i}.json`, JSON.stringify(f)));
writeFileSync(`${out}list.json`, JSON.stringify(list));
writeFileSync(`${out}version`, stamp);
console.log(`${list.length} indicators listed`);
