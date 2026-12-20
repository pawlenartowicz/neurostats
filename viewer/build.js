// Fills neurostats/_pages/ with what the wheel serves: the viewer and the
// part of NiiVue it loads in viewer/, the app page from ../web in web/.
import { cpSync, rmSync } from 'node:fs'

const here = new URL('./', import.meta.url), pages = new URL('../neurostats/_pages/', here)
const dist = new URL('viewer/', pages), niivue = new URL('node_modules/@niivue/niivue/', here)
rmSync(pages, { recursive: true, force: true })
for (const f of ['index.html', 'style.css', 'viewer.js', 'maps.js', 'fonts']) cpSync(new URL(f, here), new URL(f, dist), { recursive: true })
cpSync(new URL('dist/standalone', niivue), new URL('nv', dist), { recursive: true })
for (const f of ['LICENSE', 'LICENSE.fsleyes-plugin-mrs']) cpSync(new URL(f, niivue), new URL(`nv/${f}`, dist))
for (const f of ['index.html', 'style.css', 'app.js', 'code.js']) cpSync(new URL(`../web/${f}`, here), new URL(`web/${f}`, pages))
