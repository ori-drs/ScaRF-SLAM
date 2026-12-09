// Interactive ScaRF-SLAM reconstructions, with their LiDAR ground truth as an optional overlay:
// point clouds, one sequence at a time, picked with the pills under the view.
//
// Each cloud is a gzipped binary (static/models/<file>), downloaded and unpacked by decode-worker.js.
// models.json lists n, min and max for each reconstruction and, under "gt", for its ground truth if it has one.
// Both share one frame.
//
// To stay light: the view is drawn only when something in it changes; only the shown sequence is kept
// in memory (its points live on the GPU alone); and the pixel ratio and point size are capped.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const host = document.querySelector('.viewer[data-models]');
if (host) fetch(host.dataset.models).then((r) => r.json()).then((models) => init(host, models))
  .catch(() => { host.textContent = 'The 3D models could not be loaded.'; });

// src 0: the reconstruction, in its own colors; src 1: the ground truth, green by height as in
// scripts/eval_utils/compare_pts.py. Points above `cut` are dropped.
const VERT = `
attribute vec3 rgb;
uniform float size, scale, cut, z0, z1; uniform int src;
varying vec3 vCol;
void main() {
  if (position.z > cut) { gl_Position = vec4(2.0, 2.0, 2.0, 1.0); gl_PointSize = 0.0; return; }
  vec4 mv = modelViewMatrix * vec4(position, 1.0);
  gl_Position = projectionMatrix * mv;
  gl_PointSize = clamp(size * scale / -mv.z, 1.0, 9.0);
  float h = clamp((position.z - z0) / max(z1 - z0, 1e-3), 0.0, 1.0);
  vCol = src == 0 ? rgb : mix(vec3(0.0, 0.25, 0.05), vec3(0.55, 1.0, 0.25), h);
}`;
const FRAG = `
varying vec3 vCol;
void main() { vec2 c = gl_PointCoord - 0.5; if (dot(c, c) > 0.25) discard; gl_FragColor = vec4(vCol, 1.0); }`;

const MB = (b) => `${(b / 1e6).toFixed(1)} MB`;
const GT_DENSITY = 0.1; // share of the ground-truth points drawn at first

// one worker downloads and unpacks every cloud
const worker = new Worker(new URL('./decode-worker.js', import.meta.url));
const jobs = new Map(); let jobId = 0;
worker.onmessage = ({ data }) => {
  const job = jobs.get(data.id); if (!job) return;
  if (data.progress != null) return job.progress(data.progress);
  jobs.delete(data.id);
  if (data.error) job.reject(new Error(data.error)); else job.resolve(data);
};
const fetchCloud = (c, shuffle, progress) => new Promise((resolve, reject) => {
  const id = ++jobId; jobs.set(id, { resolve, reject, progress });
  worker.postMessage({ id, url: new URL(`static/models/${c.file}`, document.baseURI).href, bytes: c.bytes, n: c.n, min: c.min, max: c.max, rgb: c.rgb, shuffle });
});

function geometry({ pos, col }) {
  const g = new THREE.BufferGeometry();
  // once on the GPU, the arrays are not needed in the page any more
  const drop = function () { this.array = null; };
  g.setAttribute('position', new THREE.BufferAttribute(pos, 3).onUpload(drop));
  if (col) g.setAttribute('rgb', new THREE.BufferAttribute(col, 3, true).onUpload(drop));
  g.boundingSphere = new THREE.Sphere(new THREE.Vector3(), Infinity); // never frustum-culled
  return g;
}

function init(host, models) {
  host.innerHTML = `
    <div class="viewer-view">
      <div class="viewer-help">Drag to rotate · scroll or pinch to zoom · right-drag to pan</div>
      <div class="view-buttons">
        <button class="view-button" data-act="gt" aria-pressed="false">Ground truth</button>
        <button class="view-button" data-act="reset">Reset view</button>
      </div>
      <div class="sliders">
        <label class="slider" hidden>GT density <input type="range" min="0.01" max="1" step="0.01" value="${GT_DENSITY}" aria-label="Share of the ground-truth points shown"><output></output></label>
        <label class="slider">Cut height <input type="range" min="0" max="1" step="0.01" value="1" aria-label="Hide points above this height"><output></output></label>
      </div>
      <div class="viewer-status">Loading model…</div>
    </div>
    <div class="picker is-below is-scenes" role="group" aria-label="Sequence"></div>`;
  const pills = host.querySelector('.picker');
  const view = host.querySelector('.viewer-view');
  const status = host.querySelector('.viewer-status');
  const [densityRow, cutRow] = host.querySelectorAll('.slider');
  const [density, slider] = [densityRow, cutRow].map((r) => r.querySelector('input'));
  const [densityOut, cutOut] = [densityRow, cutRow].map((r) => r.querySelector('output'));
  const caption = host.parentElement.querySelector('[data-model-caption]');

  const renderer = new THREE.WebGLRenderer({ antialias: false, powerPreference: 'high-performance' });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.5));
  renderer.setClearColor(0xffffff);
  view.prepend(renderer.domElement);

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(50, 16 / 9, 0.05, 500);
  camera.up.set(0, 0, 1); // the maps are z-up
  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.zoomToCursor = true;

  // draw only when something changed: the camera, the clouds or a setting
  let dirty = true;
  const redraw = () => { dirty = true; };
  controls.addEventListener('change', redraw);
  controls.addEventListener('start', () => view.classList.add('is-active'), { once: true });

  // one set of uniforms, shared by the two materials; only `src` differs
  const shared = { size: { value: 0.04 }, scale: { value: 800 }, cut: { value: 1e9 }, z0: { value: 0 }, z1: { value: 3 } };
  const material = (src) => new THREE.ShaderMaterial({ vertexShader: VERT, fragmentShader: FRAG, uniforms: { ...shared, src: { value: src } } });
  const mats = { recon: material(0), gt: material(1) };

  const clouds = new Map(); // `${id}/${kind}` -> THREE.Points, or a pending Promise of one
  // a link such as …/#r03 opens that sequence, …/#r03/gt with the ground truth on
  const [hid, hgt] = location.hash.slice(1).split('/');
  let seq = models.find((m) => m.id === hid) || models[0];
  let gtOn = hgt === 'gt', framed = null, token = 0;
  const gtButton = host.querySelector('[data-act="gt"]');
  gtButton.setAttribute('aria-pressed', String(gtOn));

  models.forEach((m) => {
    const b = document.createElement('button');
    b.className = 'pill'; b.textContent = m.name; b.setAttribute('aria-pressed', String(m === seq));
    b.addEventListener('click', () => {
      pills.querySelectorAll('.pill').forEach((x) => x.setAttribute('aria-pressed', String(x === b)));
      seq = m; update();
    });
    pills.append(b);
  });

  function cloud(m, kind, progress) {
    const key = `${m.id}/${kind}`;
    if (!clouds.has(key)) {
      const p = fetchCloud(kind === 'gt' ? m.gt : m, kind === 'gt', progress)
        .then((d) => { const pts = new THREE.Points(geometry(d), mats[kind]); if (clouds.get(key) === p) clouds.set(key, pts); return pts; })
        .catch((e) => { clouds.delete(key); throw e; });
      clouds.set(key, p);
    }
    return clouds.get(key);
  }

  // keep only the shown sequence's clouds: free the GPU memory of the others
  function release(keep) {
    for (const [key, c] of clouds) {
      if (key.startsWith(`${keep.id}/`)) continue;
      if (c instanceof THREE.Points) c.geometry.dispose();
      clouds.delete(key);
    }
  }

  // the height range both clouds share: from the reconstruction's floor to the higher of the two tops
  const zRange = (m) => [m.min[2], Math.max(m.max[2], gtOn && m.gt ? m.gt.max[2] : -Infinity)];

  function setCut() {
    const [lo, hi] = zRange(seq), z = lo + (hi - lo) * +slider.value, off = +slider.value >= 1;
    shared.cut.value = off ? 1e9 : z;
    cutOut.textContent = off ? 'off' : `${(z - lo).toFixed(1)} m`;
    redraw();
  }

  function setDensity() {
    densityOut.textContent = `${Math.round(100 * density.value)}%`;
    const pts = clouds.get(`${seq.id}/gt`);
    if (pts instanceof THREE.Points) pts.geometry.setDrawRange(0, Math.round(seq.gt.n * density.value));
    redraw();
  }

  // the camera looks at the reconstruction obliquely, far enough back for its whole footprint to fit.
  // m.view changes that: "top" looks straight down (+x to the right, +y up the screen); an object gives an
  // exact view (az, el in degrees, az from +x toward +y; dist; target)
  const FIT = 0.9; // camera distance, in multiples of the distance at which the footprint's diagonal spans the view
  function frame(m) {
    const lo = new THREE.Vector3(...m.min), hi = new THREE.Vector3(...m.max), size = hi.clone().sub(lo);
    const r = Math.hypot(size.x, size.y) / 2, t = Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2);
    let target = lo.clone().add(hi).multiplyScalar(0.5), dir, dist;
    if (m.view === 'top') {
      target.z = lo.z;
      // a hair off vertical, so that "up" on the screen is +y and not undefined
      dir = new THREE.Vector3(0, -Math.cos(THREE.MathUtils.degToRad(89.5)), Math.sin(THREE.MathUtils.degToRad(89.5)));
      dist = 1.18 * Math.max(size.x / 2 / (t * camera.aspect), size.y / 2 / t) + size.z;
    } else if (m.view) {
      const az = THREE.MathUtils.degToRad(m.view.az), el = THREE.MathUtils.degToRad(m.view.el);
      dir = new THREE.Vector3(Math.cos(el) * Math.cos(az), Math.cos(el) * Math.sin(az), Math.sin(el));
      target = new THREE.Vector3(...m.view.target); dist = m.view.dist;
    } else {
      target.z = lo.z;
      dir = new THREE.Vector3(0.45, -0.65, 0.62).normalize();
      dist = FIT * r / Math.sin(THREE.MathUtils.degToRad(camera.fov) / 2);
    }
    camera.near = r / 400; camera.far = r * 40; camera.updateProjectionMatrix();
    camera.position.copy(target).addScaledVector(dir, dist);
    controls.target.copy(target);
    controls.update();
    redraw();
  }

  async function update() {
    const my = ++token, m = seq, useGt = gtOn && !!m.gt, kinds = useGt ? ['recon', 'gt'] : ['recon'];
    const want = kinds.map((k) => (k === 'gt' ? m.gt : m)), got = kinds.map(() => 0);
    const total = want.reduce((s, c) => s + c.bytes, 0);
    densityRow.hidden = !useGt;
    gtButton.hidden = !m.gt; // a sequence without ground truth has no overlay to offer
    if (kinds.some((k) => !(clouds.get(`${m.id}/${k}`) instanceof THREE.Points))) {
      status.hidden = false;
      status.textContent = `Loading model… (${MB(total)})`;
    }
    let pts;
    try {
      pts = await Promise.all(kinds.map((k, i) => cloud(m, k, (f) => {
        got[i] = f * want[i].bytes;
        if (my === token) status.textContent = `Loading model… ${Math.round(100 * got.reduce((s, x) => s + x, 0) / total)}% of ${MB(total)}`;
      })));
    } catch (e) {
      console.error(e);
      if (my === token) status.textContent = 'Could not load the model.';
      return;
    }
    if (my !== token) return; // another sequence was picked, or the ground truth toggled, while this one loaded
    scene.clear();
    pts.forEach((p) => scene.add(p));
    release(m);
    shared.size.value = (m.voxel || 0.03) * 1.35;
    [shared.z0.value, shared.z1.value] = [m.min[2], m.max[2]];
    if (framed !== m) { framed = m; slider.value = 1; frame(m); } // a new sequence: reset the view and the cut
    setCut(); setDensity();
    status.hidden = true;
    if (caption) caption.innerHTML = m.caption + (useGt ? ` ${m.gt.caption}` : '');
  }

  host.querySelector('.view-buttons').addEventListener('click', (e) => {
    const b = e.target.closest('button');
    if (!b) return;
    const act = b.dataset.act;
    if (act === 'reset') return framed && frame(framed);
    const on = b.getAttribute('aria-pressed') !== 'true';
    b.setAttribute('aria-pressed', String(on));
    if (act === 'gt') { gtOn = on; update(); }
  });
  slider.addEventListener('input', setCut);
  density.addEventListener('input', setDensity);

  function resize() {
    const w = view.clientWidth, h = view.clientHeight;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    // pixels per meter at a depth of 1 m, for the point size
    shared.scale.value = renderer.getDrawingBufferSize(new THREE.Vector2()).y / (2 * Math.tan(THREE.MathUtils.degToRad(camera.fov) / 2));
    redraw();
  }
  new ResizeObserver(resize).observe(view);
  resize();

  // render only while the viewer is on screen, and only when something changed; download the first
  // model once the viewer comes near
  let visible = false, started = false;
  new IntersectionObserver(([e]) => {
    visible = e.isIntersecting;
    if (visible) redraw();
    if (visible && !started) { started = true; update(); }
  }, { rootMargin: '300px' }).observe(view);
  renderer.setAnimationLoop(() => {
    if (!visible) return;
    controls.update(); // eases the camera to rest after a drag, firing 'change' while it moves
    if (!dirty) return;
    dirty = false;
    renderer.render(scene, camera);
  });
}
