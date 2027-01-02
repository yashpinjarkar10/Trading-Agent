import { pct } from './bits';

/** A 1080 by 1920 picture of the result, sized for Instagram Stories. */
export async function shareCard(battle) {
  await document.fonts.ready;
  const c = Object.assign(document.createElement('canvas'), { width: 1080, height: 1920 });
  const g = c.getContext('2d');
  const font = (size, weight = 700) => { g.font = `${weight} ${size}px "Schibsted Grotesk", system-ui, sans-serif`; };
  const write = (text, x, y, size, color, weight, align = 'left') => { font(size, weight); g.fillStyle = color; g.textAlign = align; g.fillText(text, x, y); };
  const { result, player, you, ai, rules } = battle;
  const won = result.winner === 'you';

  g.fillStyle = '#0f0f0f';
  g.fillRect(0, 0, 1080, 1920);
  write('Battle', 80, 260, 44, '#9a9a9a', 600);
  const title = { you: ['I beat', 'the AI.'], ai: ['The AI', 'beat me.'], draw: ['We tied,', 'me and the AI.'], none: ['Not enough', 'trades.'] }[result.winner];
  title.forEach((line, i) => write(line, 76, 410 + i * 150, line.length > 11 ? 104 : 150, won ? '#5b8cff' : '#dbdbdb', 800));

  const edge = [80, 700, 920, 560];
  const all = [...you.curve, ...ai.curve];
  const low = Math.min(...all);
  const span = Math.max(...all) - low || 1;
  const spot = (curve, i) => [edge[0] + (i / Math.max(curve.length - 1, 1)) * edge[2], edge[1] + edge[3] - ((curve[i] - low) / span) * edge[3]];
  g.strokeStyle = '#333333';
  g.lineWidth = 3;
  g.setLineDash([10, 12]);
  const zero = edge[1] + edge[3] - ((rules.start - low) / span) * edge[3];
  g.beginPath(); g.moveTo(edge[0], zero); g.lineTo(edge[0] + edge[2], zero); g.stroke();
  g.setLineDash([]);
  g.lineJoin = 'round';
  for (const [curve, color] of [[ai.curve, '#ffb04a'], [you.curve, '#5b8cff']]) {
    g.strokeStyle = color; g.lineWidth = 9; g.beginPath();
    curve.forEach((_, i) => g.lineTo(...spot(curve, i)));
    g.stroke();
    g.fillStyle = color; g.beginPath(); g.arc(...spot(curve, curve.length - 1), 15, 0, 7); g.fill();
  }

  write(player.name, 80, 1410, 44, '#5b8cff');
  write(pct(result.you_pct), 80, 1510, 92, '#dbdbdb', 800);
  write('AI', 1000, 1410, 44, '#ffb04a', 700, 'right');
  write(pct(result.ai_pct), 1000, 1510, 92, '#dbdbdb', 800, 'right');
  write(`${battle.day ? 'Today’s chart' : battle.name}, ${rules.bars} candles`, 80, 1620, 38, '#9a9a9a', 500);
  write(`${battle.opponent.label}. Pretend money.`, 80, 1674, 32, '#9a9a9a', 500);
  write('Can you beat it?', 80, 1784, 54, '#dbdbdb', 800);
  write(`${window.location.host}/#challenge`, 80, 1840, 36, '#9a9a9a', 500);

  const blob = await new Promise((done) => c.toBlob(done, 'image/png'));
  const file = new File([blob], 'human-vs-ai.png', { type: 'image/png' });
  if (navigator.canShare?.({ files: [file] }) && window.matchMedia('(pointer: coarse)').matches) {
    try { await navigator.share({ files: [file] }); return; } catch (err) { if (err.name === 'AbortError') return; }
  }
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement('a'), { href: url, download: file.name }).click();
  setTimeout(() => URL.revokeObjectURL(url), 5000);
}
