/** The headers of every file of the site. `base` is its address, ending in a slash. */
export const headers = base => ({
  // These two give the page SharedArrayBuffer, which Stop writes to.
  'Cross-Origin-Opener-Policy': 'same-origin',
  'Cross-Origin-Embedder-Policy': 'require-corp',
  'Content-Security-Policy': [
    `default-src ${base}`,
    `script-src ${base} 'wasm-unsafe-eval'`,
    `connect-src ${base} blob:`,
    `worker-src ${base} blob:`,
    `img-src ${base} blob: data:`,
    // Firefox checks a download that starts in a frame against frame-src.
    `frame-src ${base} blob:`,
    `form-action ${base}`,
    `base-uri ${base}`,
    // An address with a path never matches here.
    "frame-ancestors 'self'",
  ].join('; '),
})
