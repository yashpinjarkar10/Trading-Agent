import { useEffect, useRef } from 'react';
import { useQuery } from '@tanstack/react-query';
import { CandlestickSeries, ColorType, createChart } from 'lightweight-charts';
import { quoteAPI } from '../services/api';

/** Two years of daily candles, for listings TradingView's free chart won't show. */
export default function PriceChart({ symbol }) {
  const boxRef = useRef(null);
  const { data: days, error } = useQuery({
    queryKey: ['history', symbol],
    queryFn: () => quoteAPI.history(symbol),
    staleTime: 15 * 60_000,
    retry: false,
  });

  useEffect(() => {
    if (!days || !boxRef.current) return;
    const chart = createChart(boxRef.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: '#ffffff' }, textColor: '#54434e', fontFamily: 'Schibsted Grotesk, system-ui, sans-serif' },
      grid: { vertLines: { color: '#f3edf1' }, horzLines: { color: '#f3edf1' } },
      rightPriceScale: { borderColor: '#e4dae1' },
      timeScale: { borderColor: '#e4dae1' },
    });
    const up = '#0a7a4c';
    const down = '#bf2f2a';
    chart.addSeries(CandlestickSeries, { upColor: up, wickUpColor: up, borderUpColor: up, downColor: down, wickDownColor: down, borderDownColor: down }).setData(days);
    chart.timeScale().setVisibleLogicalRange({ from: days.length - 130, to: days.length + 3 });
    return () => chart.remove();
  }, [days]);

  if (!days) return <p className="p-6 text-text-muted">{error ? 'The chart couldn’t load. Try again in a minute.' : 'Loading the chart'}</p>;
  return <div ref={boxRef} role="img" aria-label="Daily price chart" className="absolute inset-0" />;
}
