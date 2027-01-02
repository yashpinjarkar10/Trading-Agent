// Draws public/share.png, the picture shown when a link to the site is shared, from Battle's own parts.
// With `npm run dev` running: node scripts/share.mjs <folder of playwright-core> [dev address]
import { createRequire } from 'module';
const { chromium } = createRequire(import.meta.url)(process.argv[2]);
const browser = await chromium.launch();
const page = await browser.newPage({ viewport: { width: 1200, height: 630 } });
await page.goto(`${process.argv[3] || 'http://localhost:5173'}/#challenge`);
await page.evaluate(async () => {
  const [{ Past }, { default: Avatar }, { default: Mascot }, React, DOM] = await Promise.all([
    import('/src/components/arena/Stage.jsx'), import('/src/components/arena/Avatar.jsx'), import('/src/components/terminal/Mascot.jsx'),
    import('/node_modules/.vite/deps/react.js'), import('/node_modules/.vite/deps/react-dom_client.js'),
  ]);
  const h = (type, props, ...children) => React.default.createElement(type, props, ...children);
  document.body.innerHTML = '<div id="share"></div>';
  const at = (style) => ({ style: { position: 'absolute', ...style } });
  const name = (left, color, text) => h('p', at({ left, width: 300, top: 352, textAlign: 'center', fontSize: 84, lineHeight: 1, fontWeight: 800, letterSpacing: '-0.03em', color }), text);
  DOM.default.createRoot(document.getElementById('share')).render(
    h('div', { className: 'arena', style: { position: 'relative', width: 1200, height: 630, overflow: 'hidden', fontFamily: '"Schibsted Grotesk"' } },
      h('div', at({ left: 0, top: 50, width: 600, height: 530, opacity: 0.45 }), h(Past)),
      h('div', at({ left: 600, top: 0, bottom: 0, width: 2, background: '#5b8cff' })),
      h('div', at({ left: 190, top: 100, width: 220 }), h(Avatar, { id: 'you-i', className: 'w-full' })),
      h('div', at({ left: 816, top: 96, width: 158 }), h(Mascot, { className: 'w-full' })),
      name(150, '#5b8cff', 'You'), name(745, '#ffb04a', 'AI'),
      h('p', at({ left: 563, top: 180, width: 76, textAlign: 'center', background: '#0f0f0f', fontSize: 36, color: '#9a9a9a', padding: '6px 0' }), 'vs'),
      h('p', at({ left: 0, right: 0, top: 492, textAlign: 'center', fontSize: 40, fontWeight: 600 }), h('span', { style: { background: '#0f0f0f', padding: '6px 22px' } }, 'Who trades a hidden chart better?')),
    ),
  );
});
await page.waitForTimeout(2500);
await page.screenshot({ path: new URL('../public/share.png', import.meta.url).pathname });
await browser.close();
