// What the tests of the app and of the site share.

import { execFile } from 'node:child_process'
import { join } from 'node:path'
import { fileURLToPath } from 'node:url'
import { promisify } from 'node:util'
import { chromium, firefox } from 'playwright'
import { serve } from '../site/serve.js'

export const BROWSERS = {
  Chromium: () => chromium.launch({ args: ['--use-angle=swiftshader', '--enable-unsafe-swiftshader'] }),
  Firefox: () => firefox.launch(),
}

// Serves the built site in SITE_DIR. Without one, builds it first in a folder of
// `tmp`; WHEEL is the Pyodide wheel of neurostats.
export async function serveSite(tmp) {
  if (process.env.SITE_DIR) return serve(process.env.SITE_DIR)
  const out = join(tmp, 'site')
  await promisify(execFile)(process.execPath, [fileURLToPath(new URL('../site/build.js', import.meta.url)), out, process.env.WHEEL ?? ''])
  return serve(out)
}

// Reports each request that a page of `context`, a frame or a worker in it makes to an
// address outside the site.
export const watchRequests = (context, site, report) => context.on('request', r => {
  if (!r.url().startsWith(site.base) && !/^(blob|data):/.test(r.url())) report(`a request outside the site: ${r.url()}`)
})

// A page of the site in a new context; `prepare` gets it before it loads. The test
// fails for what `errors` holds at its end.
export async function openSite(t, browser, site, { prepare = () => {}, query = '' } = {}) {
  const context = await browser.newContext({ viewport: { width: 1400, height: 1000 } }), page = await context.newPage(), errors = []
  t.after(async () => { await context.close(); if (errors.length) throw new Error(errors.join('\n')) })
  page.setDefaultTimeout(60000)
  page.on('pageerror', e => errors.push(e.message))
  watchRequests(context, site, message => errors.push(message))
  await prepare(page)
  await page.goto(site.base + query)
  await page.waitForSelector('#lib-list label', { state: 'attached' })
  return { page, errors }
}

export const SMALL = 'res = brain.glm(behavior).fwe(n_perm=50)'
export const BRAIN = n => `rng = np.random.default_rng(1)\nm = np.ones((8, 8, 8), bool)\nbrain = ns.Volume(rng.standard_normal((${n}, 512)), ns.Domain.from_mask(m))`
export const BEHAVIOR = n => `behavior = ns.Behavior(np.random.default_rng(2).standard_normal(${n}))`

export const cell = (page, i) => page.locator(`.cell[data-i="${i}"]`), step = (page, i) => page.locator(`#steps li[data-i="${i}"]`)
export const write = (page, i, code) => page.fill(`#t${i}`, code)
export const colour = (page, i) => cell(page, i).evaluate(e => ['grey', 'green', 'yellow', 'red'].find(c => e.classList.contains(c)))
export const colours = async (page, ...parts) => (await Promise.all(parts.map(i => colour(page, i)))).join(' ')
export const idle = page => page.waitForFunction(() => !document.querySelector('[data-a=stop]'))
export async function go(page, i) {
  await step(page, i).locator('.go').click()
  await idle(page)
}
export const viewed = page => page.waitForFunction(() => !document.querySelector('#vis').hidden && document.querySelector('#vis').contentWindow.viewer?.ready)
