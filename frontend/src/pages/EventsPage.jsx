import { useMemo, useState } from 'react';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { eventsAPI } from '../services/events';
import EventMap from '../components/events/EventMap';
import FilterBar, { DEFAULT_FILTERS, loadFilters } from '../components/events/FilterBar';
import RecentList, { RecentListSkeleton } from '../components/events/RecentList';
import Retry from '../components/ui/Retry';

const HOURS = { '24h': 24, '7d': 24 * 7, '30d': 24 * 30 };
const NONE = [];

export default function EventsPage() {
  const [filters, setFilters] = useState(loadFilters);
  const [selectedId, setSelectedId] = useState(null);

  const apiFilters = useMemo(() => ({
    since: new Date(Date.now() - (HOURS[filters.timeRangeId] ?? HOURS['7d']) * 3600 * 1000).toISOString(),
    categories: filters.categories,
    min_severity: filters.minSeverity,
    min_market_impact: filters.minMarketImpact,
    limit: 2000,
  }), [filters]);

  const { data, error, isLoading, refetch } = useQuery({
    queryKey: ['events', apiFilters],
    queryFn: () => eventsAPI.list(apiFilters),
    placeholderData: keepPreviousData,
    // Slower sources arrive a few seconds after the first ones.
    refetchInterval: (query) => (query.state.data?.loading ? 4000 : 5 * 60_000),
  });

  const events = data?.items ?? NONE;
  const selected = events.find((e) => e.id === selectedId) ?? null;
  const select = (event) => setSelectedId(event?.id ?? null);

  return (
    <div className="lg:h-full flex flex-col">
      <div className="px-4 lg:px-8 py-4 border-b">
        <div className="flex flex-wrap items-baseline gap-x-4 mb-3">
          <h1 className="text-2xl font-bold">World events</h1>
          <p className="text-text-secondary">
            {error ? <>Events couldn’t be loaded. <Retry onClick={refetch} /></>
              : isLoading ? 'Loading events'
                : <>{events.length} events that could move prices.{filters.minSeverity === DEFAULT_FILTERS.minSeverity && <> Minor ones are hidden. <button type="button" onClick={() => setFilters({ ...filters, minSeverity: 1 })} className="text-accent underline underline-offset-4 focus-ring rounded">Show them</button></>}</>}
          </p>
        </div>
        <FilterBar filters={filters} onChange={setFilters} />
      </div>
      <div className="flex-1 min-h-0 flex flex-col-reverse lg:grid lg:grid-cols-[340px_minmax(0,1fr)] lg:grid-rows-[minmax(0,1fr)]">
        <div className="h-[420px] lg:h-auto min-h-0 lg:border-r">{data ? <RecentList events={events} selectedId={selectedId} onSelect={select} /> : isLoading && <RecentListSkeleton />}</div>
        <div className="h-[460px] lg:h-auto border-b lg:border-b-0"><EventMap events={events} selected={selected} onSelect={select} /></div>
      </div>
    </div>
  );
}
