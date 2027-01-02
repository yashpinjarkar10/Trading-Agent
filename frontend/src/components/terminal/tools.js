// Tool groups in TradingView's order. Each tool: [lightweight-charts-drawing kind, name, icon if it isn't draw-<kind>, hotkey].
export const GROUPS = [
  ['Trend tools', [
    ['Lines', [['trend-line', 'Trendline', null, 'Alt T'], ['ray', 'Ray'], ['info-line', 'Info line'], ['extended-line', 'Extended line'], ['trend-angle', 'Trend angle'], ['horizontal-line', 'Horizontal line', null, 'Alt H'], ['horizontal-ray', 'Horizontal ray', null, 'Alt J'], ['vertical-line', 'Vertical line', null, 'Alt V'], ['cross-line', 'Crossline', null, 'Alt C']]],
    ['Channels', [['parallel-channel', 'Parallel channel'], ['regression-trend', 'Regression trend'], ['flat-top-bottom', 'Flat top/bottom'], ['disjoint-channel', 'Disjoint channel']]],
    ['Pitchforks', [['pitchfork', 'Pitchfork'], ['schiff-pitchfork', 'Schiff pitchfork'], ['modified-schiff-pitchfork', 'Modified Schiff pitchfork'], ['inside-pitchfork', 'Inside pitchfork']]],
  ]],
  ['Gann and Fibonacci tools', [
    ['Fibonacci', [['fib-retracement', 'Fib retracement', 'draw-fib', 'Alt F'], ['trend-based-fib-extension', 'Trend-based fib extension'], ['fib-channel', 'Fib channel'], ['fib-time-zone', 'Fib time zone'], ['fib-speed-resistance-fan', 'Fib speed resistance fan'], ['trend-based-fib-time', 'Trend-based fib time'], ['fib-circles', 'Fib circles'], ['fib-spiral', 'Fib spiral'], ['fib-speed-resistance-arcs', 'Fib speed resistance arcs'], ['fib-wedge', 'Fib wedge'], ['pitchfan', 'Pitchfan']]],
    ['Gann', [['gann-box', 'Gann box'], ['gann-square-fixed', 'Gann square fixed'], ['gann-square', 'Gann square'], ['gann-fan', 'Gann fan']]],
  ]],
  ['Patterns', [
    ['Chart patterns', [['xabcd-pattern', 'XABCD pattern', 'draw-pattern'], ['cypher-pattern', 'Cypher pattern'], ['head-and-shoulders', 'Head and shoulders'], ['abcd-pattern', 'ABCD pattern'], ['triangle-pattern', 'Triangle pattern'], ['three-drives-pattern', 'Three drives pattern']]],
    ['Elliott waves', [['elliott-impulse', 'Elliott impulse (1 2 3 4 5)', 'draw-elliott-impulse-wave-1-2-3-4-5'], ['elliott-correction', 'Elliott correction (A B C)', 'draw-elliott-correction-wave-a-b-c'], ['elliott-triangle', 'Elliott triangle (A B C D E)', 'draw-elliott-triangle-wave-a-b-c-d-e'], ['elliott-double-combo', 'Elliott double combo (W X Y)', 'draw-elliott-double-combo-wave-w-x-y'], ['elliott-triple-combo', 'Elliott triple combo (W X Y X Z)', 'draw-elliott-triple-combo-wave-w-x-y-x-z']]],
    ['Cycles', [['cyclic-lines', 'Cyclic lines'], ['time-cycles', 'Time cycles'], ['sine-line', 'Sine line']]],
  ]],
  ['Risk/reward and measuring', [
    ['Risk and reward', [['long-position', 'Long position', 'draw-position', 'Alt L'], ['short-position', 'Short position', null, 'Alt S'], ['position-forecast', 'Position forecast'], ['bar-pattern', 'Bars pattern'], ['sector', 'Sector']]],
    ['Volume-based', [['anchored-vwap', 'Anchored VWAP'], ['fixed-range-volume-profile', 'Fixed range volume profile'], ['anchored-volume-profile', 'Anchored volume profile']]],
    ['Measurers', [['price-range', 'Price range'], ['date-range', 'Date range'], ['date-and-price-range', 'Date and price range']]],
  ]],
  ['Shapes', [
    ['Brushes', [['brush', 'Brush'], ['highlighter', 'Highlighter']]],
    ['Arrows', [['arrow-marker', 'Arrow marker'], ['arrow', 'Arrow'], ['arrow-mark-up', 'Arrow mark up'], ['arrow-mark-down', 'Arrow mark down']]],
    ['Shapes', [['rectangle', 'Rectangle', null, 'Alt R'], ['rotated-rectangle', 'Rotated rectangle'], ['path', 'Path'], ['circle', 'Circle'], ['ellipse', 'Ellipse'], ['polyline', 'Polyline'], ['triangle', 'Triangle'], ['arc', 'Arc'], ['curve', 'Curve'], ['double-curve', 'Double curve']]],
  ]],
  ['Text and notes', [
    ['Text and notes', [['text', 'Text'], ['note', 'Note'], ['price-note', 'Price note'], ['pin', 'Pin'], ['callout', 'Callout'], ['comment', 'Comment'], ['price-label', 'Price label'], ['signpost', 'Signpost'], ['flag-mark', 'Flag mark']]],
  ]],
].map(([title, sections]) => ({ title, sections: sections.map(([name, tools]) => [name, tools.map(([id, label, icon, key]) => ({ id, label, icon: icon || `draw-${id}`, key }))]) }));

export const TOOLS = Object.fromEntries(GROUPS.flatMap((g) => g.sections.flatMap(([, tools]) => tools)).map((t) => [t.id, t]));
/** Alt + letter -> tool. By physical key, since Alt types symbols on a Mac. */
export const HOTKEYS = Object.fromEntries(Object.values(TOOLS).filter((t) => t.key).map((t) => [`Key${t.key.slice(-1)}`, t.id]));

export const CHART_TYPES = [
  ['candles', 'Candles', 'menu-candles-candles'], ['hollow', 'Hollow candles', 'menu-candles-hollow-candles'], ['bars', 'Bars', 'menu-candles-bars'],
  ['heikin', 'Heikin Ashi', 'menu-candles-heikin-ashi'], ['line', 'Line', 'menu-candles-line'], ['area', 'Area', 'menu-candles-area'], ['baseline', 'Baseline', 'menu-candles-baseline'],
];
