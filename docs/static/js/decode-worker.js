// Downloads and unpacks one point cloud off the main thread, so the page never stalls while it does.
// In:  { id, url, bytes, n, min, max, rgb, shuffle }
// Out: { id, progress } while downloading, then { id, pos, col } (col is null for an uncolored cloud)
//      or { id, error }.
// The decompressed file holds for x, y, z in turn the low bytes [n] then the high bytes [n] of the position
// quantized to uint16 over [min, max]; a colored cloud then has r[n], g[n], b[n] as uint8.
self.onmessage = async ({ data: c }) => {
  try {
    const r = await fetch(c.url);
    if (!r.ok) throw new Error(`${c.url}: ${r.status}`);
    const total = +r.headers.get('content-length') || c.bytes, reader = r.body.getReader(), parts = [];
    let got = 0, last = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      parts.push(value); got += value.length;
      const f = Math.min(got / total, 1);
      if (f - last > 0.02) { last = f; self.postMessage({ id: c.id, progress: f }); }
    }
    let blob = new Blob(parts);
    const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
    // a server may already have undone the gzip: check for its magic number
    const buf = head[0] === 0x1f && head[1] === 0x8b
      ? await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer()
      : await blob.arrayBuffer();
    blob = null;

    const n = c.n, raw = new Uint8Array(buf), pos = new Float32Array(3 * n);
    for (let a = 0; a < 3; a++) {
      const lo = a * 2 * n, hi = lo + n, s = (c.max[a] - c.min[a]) / 65535, o = c.min[a];
      for (let i = 0; i < n; i++) pos[3 * i + a] = o + (raw[lo + i] | (raw[hi + i] << 8)) * s;
    }
    let col = null;
    if (c.rgb !== false) {
      col = new Uint8Array(3 * n);
      const c0 = 6 * n;
      for (let a = 0; a < 3; a++) for (let i = 0; i < n; i++) col[3 * i + a] = raw[c0 + a * n + i];
    }
    // the file is sorted along a space-filling curve; shuffled, any first k points are an even thinning
    if (c.shuffle) {
      let seed = 1;
      const rand = () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296);
      for (let i = n - 1; i > 0; i--) {
        const j = Math.floor(rand() * (i + 1));
        for (let a = 0; a < 3; a++) { const t = pos[3 * i + a]; pos[3 * i + a] = pos[3 * j + a]; pos[3 * j + a] = t; }
        if (col) for (let a = 0; a < 3; a++) { const t = col[3 * i + a]; col[3 * i + a] = col[3 * j + a]; col[3 * j + a] = t; }
      }
    }
    self.postMessage({ id: c.id, pos, col }, col ? [pos.buffer, col.buffer] : [pos.buffer]);
  } catch (e) {
    self.postMessage({ id: c.id, error: String(e) });
  }
};
