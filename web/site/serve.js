// The built site on this computer, for the tests: node serve.js OUT_DIR.
// The headers are those of _headers, with the address of this server.

import { readFileSync, statSync } from 'node:fs'
import { createServer } from 'node:http'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { headers } from './headers.js'

const TYPES = { html: 'text/html', js: 'text/javascript', mjs: 'text/javascript', css: 'text/css', json: 'application/json', wasm: 'application/wasm' }

export async function serve(dir) {
  const server = createServer((req, res) => {
    const { pathname } = new URL(req.url, 'http://x')
    const file = join(dir, pathname.endsWith('/') ? `${pathname}index.html` : pathname)
    if (!pathname.startsWith('/neurostats/') || !statSync(file, { throwIfNoEntry: false })?.isFile()) return res.writeHead(404).end()
    res.writeHead(200, { 'Content-Type': TYPES[file.split('.').pop()] ?? 'application/octet-stream', ...headers(base) }).end(readFileSync(file))
  })
  await new Promise(done => server.listen(0, '127.0.0.1', done))
  const base = `http://127.0.0.1:${server.address().port}/neurostats/`
  return { base, close: () => { server.closeAllConnections(); server.close() } }
}

if (process.argv[1] === fileURLToPath(import.meta.url)) console.log((await serve(process.argv[2])).base)
