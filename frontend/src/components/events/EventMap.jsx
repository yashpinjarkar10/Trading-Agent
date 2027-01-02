import { useEffect, useRef, useState } from 'react';
import { createPortal } from 'react-dom';
import { Map as MapLibre, NavigationControl, Popup, setWorkerUrl } from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?url';
import 'maplibre-gl/dist/maplibre-gl.css';
import { CATEGORY_COLOR } from '../../config/categories';
import EventBox from './EventBox';

setWorkerUrl(workerUrl);

const WORLD = [[-179.9, -58], [179.9, 80]];
const EVENT_ZOOM = 5;
const EMPTY = { type: 'FeatureCollection', features: [] };
// Natural Earth leaves disputed Abyei (Sudan/South Sudan) empty; without this it looks like a lake.
const ABYEI = { type: 'Polygon', coordinates: [[[27.7, 9.1], [29.1, 9.1], [29.1, 10.4], [27.7, 10.4], [27.7, 9.1]]] };
const COLOR = ['match', ['get', 'category'], ...Object.entries(CATEGORY_COLOR).flat(), '#9aa5b1'];
const FONT = ['Schibsted Grotesk'];

const toGeoJSON = (events) => ({
  type: 'FeatureCollection',
  features: events
    .filter((e) => e.lat != null && e.lng != null)
    .map((e) => ({
      type: 'Feature',
      geometry: { type: 'Point', coordinates: [e.lng, e.lat] },
      properties: { id: String(e.id), category: e.category, severity: e.severity ?? 1, title: e.title },
    })),
});

const label = (color, size, halo) => ({
  paint: { 'text-color': color, 'text-halo-color': halo, 'text-halo-width': 1.4 },
  layout: { 'text-font': FONT, 'text-size': size, 'text-max-width': 8 },
});

function mapStyle() {
  const country = label('#b8b8b8', ['interpolate', ['linear'], ['zoom'], 1, 10, 5, 15], '#141414');
  const city = label('#dbdbdb', 12, '#141414');
  const bySeverity = (small, large) => ['interpolate', ['linear'], ['get', 'severity'], 1, small, 10, large];
  const size = ['interpolate', ['linear'], ['zoom'], 1, bySeverity(2.5, 9), 6, bySeverity(6, 16)];
  return {
    version: 8,
    sources: {
      countries: { type: 'geojson', data: '/map/countries.geojson', attribution: 'Natural Earth' },
      abyei: { type: 'geojson', data: ABYEI },
      names: { type: 'geojson', data: EMPTY },
      cities: { type: 'geojson', data: '/map/cities.geojson' },
      events: { type: 'geojson', data: EMPTY },
      selected: { type: 'geojson', data: EMPTY },
    },
    layers: [
      { id: 'sea', type: 'background', paint: { 'background-color': '#0b0e12' } },
      { id: 'abyei', type: 'fill', source: 'abyei', paint: { 'fill-color': '#262626' } },
      { id: 'land', type: 'fill', source: 'countries', paint: { 'fill-color': '#262626' } },
      { id: 'borders', type: 'line', source: 'countries', layout: { 'line-join': 'round' }, paint: { 'line-color': '#565656', 'line-width': ['interpolate', ['linear'], ['zoom'], 1, 0.6, 6, 1.4] } },
      { id: 'city-dots', type: 'circle', source: 'cities', minzoom: 3.6, paint: { 'circle-radius': 2, 'circle-color': '#9a9a9a' } },
      { id: 'city-names', type: 'symbol', source: 'cities', minzoom: 3.6, paint: city.paint, layout: { ...city.layout, 'text-field': ['get', 'name'], 'text-anchor': 'top', 'text-offset': [0, 0.35], 'symbol-sort-key': ['get', 'scalerank'] } },
      { id: 'country-names', type: 'symbol', source: 'names', paint: country.paint, layout: { ...country.layout, 'text-field': ['get', 'name'], 'symbol-sort-key': ['get', 'rank'] } },
      // Every event is its own dot: bigger means more severe, and severe ones sit on top.
      { id: 'dots', type: 'circle', source: 'events', layout: { 'circle-sort-key': ['get', 'severity'] }, paint: { 'circle-color': COLOR, 'circle-radius': size, 'circle-opacity': 0.8, 'circle-stroke-width': ['interpolate', ['linear'], ['zoom'], 1, 0.75, 5, 1.5], 'circle-stroke-color': '#0b0e12' } },
      { id: 'selected-ring', type: 'circle', source: 'selected', paint: { 'circle-color': COLOR, 'circle-radius': 9, 'circle-stroke-width': 3, 'circle-stroke-color': '#ffffff' } },
    ],
  };
}

/** Flat world map. Pick an event (here or in the list) to fly to it and open its box. */
export default function EventMap({ events, selected, onSelect }) {
  const holder = useRef(null);
  const mapRef = useRef(null);
  const latest = useRef({});
  const [ready, setReady] = useState(false);
  const [box, setBox] = useState(null);
  latest.current = { events, onSelect };

  useEffect(() => {
    const map = new MapLibre({
      container: holder.current,
      style: mapStyle(),
      bounds: WORLD,
      maxBounds: [[-180, -72], [180, 84]],
      maxZoom: 9,
      renderWorldCopies: false,
      dragRotate: false,
      pitchWithRotate: false,
      touchPitch: false,
      attributionControl: { compact: true },
      // On phones one finger scrolls the page and two fingers move the map.
      cooperativeGestures: window.matchMedia('(pointer: coarse)').matches,
    });
    mapRef.current = map;
    map.touchZoomRotate.disableRotation();
    map.keyboard.disableRotation();
    map.addControl(new NavigationControl({ showCompass: false }), 'top-right');

    // One name per country, at the spot Natural Earth recommends.
    fetch('/map/countries.geojson').then((r) => r.json()).then((world) => {
      if (mapRef.current !== map) return;
      const names = {
        type: 'FeatureCollection',
        features: world.features.map(({ properties: p }) => ({
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [p.LABEL_X, p.LABEL_Y] },
          properties: { name: p.NAME, rank: p.LABELRANK },
        })),
      };
      const apply = () => map.getSource('names')?.setData(names);
      if (map.isStyleLoaded()) apply(); else map.once('load', apply);
    }).catch(() => {});

    map.on('load', () => setReady(true));

    map.on('click', (e) => {
      const near = [[e.point.x - 5, e.point.y - 5], [e.point.x + 5, e.point.y + 5]];
      const [hit] = map.queryRenderedFeatures(near, { layers: ['dots'] });
      const event = hit && latest.current.events.find((ev) => String(ev.id) === hit.properties.id);
      latest.current.onSelect(event ?? null);
    });
    map.on('mouseenter', 'dots', () => { map.getCanvas().style.cursor = 'pointer'; });
    map.on('mouseleave', 'dots', () => { map.getCanvas().style.cursor = ''; });

    const resize = new ResizeObserver(() => map.resize());
    resize.observe(holder.current);
    return () => { resize.disconnect(); mapRef.current = null; map.remove(); };
  }, []);

  useEffect(() => {
    if (ready) mapRef.current?.getSource('events').setData(toGeoJSON(events));
  }, [events, ready]);

  const id = selected?.id;
  useEffect(() => {
    const map = mapRef.current;
    if (!ready || !map) return undefined;
    map.getSource('selected').setData(toGeoJSON(selected ? [selected] : []));
    if (!selected || selected.lat == null) return undefined;

    const at = [selected.lng, selected.lat];
    const node = document.createElement('div');
    const popup = new Popup({ closeButton: false, closeOnClick: false, maxWidth: 'none', offset: 16, className: 'event-popup' })
      .setLngLat(at).setDOMContent(node).addTo(map);
    setBox(node);
    // Land the event below the middle, so its box fits above it.
    map.flyTo({ center: at, zoom: Math.max(map.getZoom(), EVENT_ZOOM), offset: [0, Math.min(130, map.getContainer().clientHeight / 5)], duration: 1400 });
    return () => { popup.remove(); setBox(null); };
    // Keyed on the id: a data refresh must not re-open the box or move the map.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [id, ready]);

  const showWorld = () => { onSelect(null); mapRef.current?.fitBounds(WORLD, { duration: 900 }); };

  return (
    <div className="relative w-full h-full">
      <div ref={holder} className="w-full h-full" aria-label="World map of events" />
      <button onClick={showWorld} className="absolute top-2.5 left-2.5 h-9 px-3 bg-bg-elevated border border-border-strong text-sm font-medium hover:bg-accent-soft focus-ring">
        Whole world
      </button>
      {box && selected && createPortal(<EventBox event={selected} onClose={() => onSelect(null)} />, box)}
    </div>
  );
}
