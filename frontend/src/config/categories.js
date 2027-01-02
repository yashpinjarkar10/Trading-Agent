// Bright enough to read as dots on the dark map and as swatches on the page.
export const CATEGORIES = [
  { id: 'conflict', label: 'Conflict', color: '#f0625a' },
  { id: 'protest', label: 'Protest', color: '#f5943a' },
  { id: 'politics', label: 'Politics', color: '#a78bfa' },
  { id: 'disaster_nat', label: 'Natural disaster', color: '#38bcd8' },
  { id: 'disaster_hum', label: 'Humanitarian', color: '#d9c15c' },
  { id: 'economy', label: 'Economy', color: '#4cc38a' },
  { id: 'health', label: 'Health', color: '#f472b6' },
  { id: 'discovery', label: 'Discovery', color: '#6b9bff' },
  { id: 'other', label: 'Other', color: '#9aa5b1' },
];

export const CATEGORY_COLOR = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.color]));
export const CATEGORY_LABEL = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.label]));
