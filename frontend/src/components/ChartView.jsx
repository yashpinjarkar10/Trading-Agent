import { useEffect, useRef } from 'react';

function loadTradingView() {
  return new Promise((resolve) => {
    if (window.TradingView) return resolve(window.TradingView);
    const existing = document.getElementById('tv-script');
    if (existing) {
      existing.addEventListener('load', () => resolve(window.TradingView));
      return;
    }
    const s = document.createElement('script');
    s.id = 'tv-script';
    s.src = 'https://s3.tradingview.com/tv.js';
    s.async = true;
    s.onload = () => resolve(window.TradingView);
    document.body.appendChild(s);
  });
}

// TradingView names Indian listings differently from Yahoo (RELIANCE.NS, RELIANCE.BO).
const toTradingView = (s) => s.replace(/^(.+)\.(NS|BO)$/, 'BSE:$1').replace(/^([A-Z0-9]+)-USD$/, '$1USD');

export default function ChartView({ symbol = 'AAPL', height = '100%' }) {
  const containerId = useRef(`tv_chart_${Math.random().toString(36).slice(2)}`).current;

  useEffect(() => {
    let cancelled = false;
    loadTradingView().then((TV) => {
      if (cancelled || !TV) return;
      const el = document.getElementById(containerId);
      if (el) el.innerHTML = '';
      // Bug #7: accept bare ticker; TV auto-resolves exchange.
      const s = toTradingView(String(symbol || 'AAPL').trim().toUpperCase());
      new TV.widget({
        autosize: true,
        symbol: s,
        interval: 'D',
        timezone: 'exchange',
        theme: 'light',
        style: '1',
        locale: 'en',
        toolbar_bg: '#ffffff',
        enable_publishing: false,
        allow_symbol_change: false,
        container_id: containerId,
        studies: ['MASimple@tv-basicstudies', 'RSI@tv-basicstudies'],
        hide_side_toolbar: true,
        save_image: false,
        backgroundColor: '#ffffff',
        gridColor: '#f3edf1',
      });
    });
    return () => { cancelled = true; };
  }, [symbol, containerId]);

  return (
    <div className="relative h-full overflow-hidden rounded-lg border">
      <div id={containerId} style={{ height, width: '100%' }} className="absolute inset-0" />
    </div>
  );
}
