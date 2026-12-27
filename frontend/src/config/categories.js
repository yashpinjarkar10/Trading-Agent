// Dark enough to read as dots on the light map and as swatches on white.
export const CATEGORIES = [
  { id: 'conflict', label: 'Conflict', color: '#c62828' },
  { id: 'protest', label: 'Protest', color: '#e07b00' },
  { id: 'politics', label: 'Politics', color: '#6a3fc4' },
  { id: 'disaster_nat', label: 'Natural disaster', color: '#0c86a3' },
  { id: 'disaster_hum', label: 'Humanitarian', color: '#a0662a' },
  { id: 'economy', label: 'Economy', color: '#0a7a4c' },
  { id: 'health', label: 'Health', color: '#d0337f' },
  { id: 'discovery', label: 'Discovery', color: '#2b5fd9' },
  { id: 'other', label: 'Other', color: '#66707f' },
];

export const CATEGORY_COLOR = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.color]));
export const CATEGORY_LABEL = Object.fromEntries(CATEGORIES.map((c) => [c.id, c.label]));
