const INDEX = { '^NSEI': 'NIFTY 50', '^NSEBANK': 'NIFTY BANK', '^BSESN': 'SENSEX', '^GSPC': 'S&P 500', '^IXIC': 'NASDAQ', '^DJI': 'DOW JONES' };

/** What people call it: RELIANCE, not RELIANCE.NS. */
export const shortSymbol = (s) => INDEX[s] || s.replace(/(\.[A-Z]{1,3}|-USD)$/, '').replace(/^\^/, '');

/**
 * The same listing in TradingView's free chart, or null when that chart isn't
 * allowed to show it (NSE, London, Tokyo, Hong Kong and most indices).
 */
export function tradingViewSymbol(s) {
  if (s === '^BSESN') return 'BSE:SENSEX';
  if (s.startsWith('^')) return null;
  if (s.endsWith('-USD')) return s.replace('-', '');
  const [, base, suffix] = s.match(/^(.+?)(?:\.([A-Z]{1,3}))?$/);
  if (!suffix) return base.replace('-', '.');
  if (suffix === 'NS' || suffix === 'BO') return `BSE:${base.replace(/[&-]/g, '_')}`;
  const prefix = { TO: 'TSX', DE: 'XETR', AX: 'ASX' }[suffix];
  return prefix ? `${prefix}:${base.replace('-', '.')}` : null;
}
