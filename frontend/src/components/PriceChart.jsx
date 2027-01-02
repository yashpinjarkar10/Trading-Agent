import { useEffect, useRef } from 'react';
import { useQuery } from '@tanstack/react-query';
import { CandlestickSeries, ColorType, createChart } from 'lightweight-charts';
import { quoteAPI } from '../services/api';
import Retry from './ui/Retry';

/** Two years of daily candles, for listings TradingView's free chart won't show. */
export default function PriceChart({ symbol }) {
  const boxRef = useRef(null);
  const { data: days, error, refetch } = useQuery({
    queryKey: ['history', symbol],
    queryFn: () => quoteAPI.history(symbol),
    staleTime: 15 * 60_000,
    retry: false,
  });

  useEffect(() => {
    if (!days || !boxRef.current) return;
    const chart = createChart(boxRef.current, {
      autoSize: true,
      layout: { background: { type: ColorType.Solid, color: '#0f0f0f' }, textColor: '#b8b8b8', fontFamily: 'Schibsted Grotesk, system-ui, sans-serif' },
      grid: { vertLines: { color: '#1f1f1f' }, horzLines: { color: '#1f1f1f' } },
      rightPriceScale: { borderColor: '#333333' },
      timeScale: { borderColor: '#333333' },
    });
    const up = '#22ab94';
    const down = '#f7525f';
    chart.addSeries(CandlestickSeries, { upColor: up, wickUpColor: up, borderUpColor: up, downColor: down, wickDownColor: down, borderDownColor: down }).setData(days);
    chart.timeScale().setVisibleLogicalRange({ from: days.length - 130, to: days.length + 3 });
    return () => chart.remove();
  }, [days]);

  if (!days) return <p className="p-6 text-text-muted">{error ? <>The chart couldn’t be loaded. <Retry onClick={refetch} /></> : 'Loading the chart'}</p>;
  return <div ref={boxRef} role="img" aria-label="Daily price chart" className="absolute inset-0" />;
}
