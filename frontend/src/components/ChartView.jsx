import { Suspense, lazy, useEffect, useRef } from 'react';
import { tradingViewSymbol } from '../utils/symbol';

const PriceChart = lazy(() => import('./PriceChart'));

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

export default function ChartView({ symbol, height = '100%' }) {
  const containerId = useRef(`tv_chart_${Math.random().toString(36).slice(2)}`).current;

  const listing = tradingViewSymbol(symbol);

  useEffect(() => {
    if (!listing) return;
    let cancelled = false;
    loadTradingView().then((TV) => {
      if (cancelled || !TV) return;
      const el = document.getElementById(containerId);
      if (el) el.innerHTML = '';
      new TV.widget({
        autosize: true,
        symbol: listing,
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
  }, [listing, containerId]);

  return (
    <div className="relative h-full overflow-hidden rounded-lg border">
      {listing
        ? <div key={listing} id={containerId} style={{ height, width: '100%' }} className="absolute inset-0" />
        : <Suspense fallback={null}><PriceChart symbol={symbol} /></Suspense>}
    </div>
  );
}
