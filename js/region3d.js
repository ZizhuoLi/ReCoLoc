'use strict';
/* One Gaussian in 3D with the viewing rays of its queries. three.js is loaded when the section comes near. */
{
  const card = document.querySelector('#region-card'), host = document.querySelector('#region-3d'), photo = document.querySelector('#region-photo');
  const slider = document.querySelector('#region-slider'), button = document.querySelector('#region-play');
  const BLUE = 0x0f6be6, ORANGE = 0xff6414, INK = 0x2a3140, still = matchMedia('(prefers-reduced-motion: reduce)').matches;
  const text = (id, value) => { document.querySelector(id).textContent = value; };
  let region = REGIONS[0], now = 0, before = 0, blend = 1, playing = false, wanted = !still, visible = false, timer = 0, stage = null;
  const sprites = {}, sprite = r => sprites[r.image] ||= Object.assign(new Image(), { src: asset(r.image), onload: () => drawPhoto() });

  /* ---------- the query photo ---------- */
  function drawPhoto() {
    const w = photo.clientWidth, d = Math.min(2, devicePixelRatio || 1);
    if (!w) return;
    if (photo.width !== Math.round(w * d)) photo.width = photo.height = Math.round(w * d);
    const g = photo.getContext('2d'), im = sprite(region), u = blend * blend * (3 - 2 * blend);
    g.setTransform(d, 0, 0, d, 0, 0); g.clearRect(0, 0, w, w);
    if (!im.naturalWidth) return;
    const T = im.naturalWidth / region.cols, show = i => g.drawImage(im, T * (i % region.cols), T * Math.floor(i / region.cols), T, T, 0, 0, w, w);
    show(before); g.globalAlpha = u; show(now); g.globalAlpha = 1;
    const a = region.queries[before], b = region.queries[now], at = k => [0, 1].map(i => (a[k][i] + (b[k][i] - a[k][i]) * u) * w), k = at('k'), c = at('c'), p = at('p');
    const line = (width, colour) => { g.beginPath(); g.moveTo(...k); g.lineTo(...c); g.lineWidth = width; g.lineCap = 'round'; g.strokeStyle = colour; g.stroke(); };
    const disc = (q, colour) => { g.beginPath(); g.arc(...q, 8.5, 0, 7); g.fillStyle = '#fff'; g.fill(); g.beginPath(); g.arc(...q, 6.5, 0, 7); g.fillStyle = colour; g.fill(); };
    line(6, 'rgba(15,18,26,.45)'); line(3.5, '#ff6414');
    g.beginPath(); g.arc(...k, 14, 0, 7); g.lineWidth = 6.5; g.strokeStyle = 'rgba(15,18,26,.6)'; g.stroke(); g.lineWidth = 3.5; g.strokeStyle = '#fff'; g.stroke();
    disc(c, '#ff6414'); disc(p, '#0f6be6');
  }

  /* ---------- the 3D view ---------- */
  function build() {
    const T = THREE, V = a => new T.Vector3(...a);
    let renderer;
    try { renderer = new T.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'low-power' }); } catch { host.classList.add('off'); return null; }
    renderer.setPixelRatio(Math.min(2, devicePixelRatio || 1));
    host.prepend(renderer.domElement);
    const scene = new T.Scene(), camera = new T.PerspectiveCamera(24, 1, .1, 60), world = new T.Group();
    scene.add(world, new T.HemisphereLight(0xffffff, 0xd4dbe8, 2.1));
    const sun = new T.DirectionalLight(0xffffff, 2.2); sun.position.set(-2, 4, 5); scene.add(sun);
    const glass = (power, strength, inside, colour = 0x3b7ff0) => new T.ShaderMaterial({
      transparent: true, depthWrite: false, side: T.FrontSide, uniforms: { tint: { value: new T.Color(colour) } },
      vertexShader: 'varying vec3 n, v; void main(){ vec4 p = modelViewMatrix * vec4(position, 1.); n = normalize(normalMatrix * normal); v = normalize(-p.xyz); gl_Position = projectionMatrix * p; }',
      fragmentShader: `uniform vec3 tint; varying vec3 n, v; void main(){ float f = clamp(dot(normalize(n), normalize(v)), 0., 1.); float a = ${inside ? `pow(f, ${power})` : `.05 + pow(1. - f, ${power})`} * ${strength}; float s = pow(max(dot(reflect(-normalize(v), normalize(n)), normalize(vec3(-.62, .74, .26))), 0.), 60.) * ${inside ? '0.' : '.5'}; gl_FragColor = vec4(mix(tint, vec3(1.), clamp(s * 3., 0., 1.)), clamp(a + s * 1.6, 0., 1.));\n#include <colorspace_fragment>\n}`
    });
    const ball = new T.SphereGeometry(1, 96, 64), small = new T.SphereGeometry(1, 40, 28), rod = new T.CylinderGeometry(1, 1, 1, 20), up = new T.Vector3(0, 1, 0);
    const solid = (colour, glow = .32) => new T.MeshStandardMaterial({ color: colour, roughness: .34, emissive: colour, emissiveIntensity: glow, transparent: true });
    const between = (mesh, a, b, r) => { const d = b.clone().sub(a), l = d.length(); mesh.visible = l > 1e-4; mesh.position.copy(a).addScaledVector(d, .5); mesh.scale.set(r, Math.max(l, 1e-4), r); if (l > 1e-4) mesh.quaternion.setFromUnitVectors(up, d.normalize()); };
    const center = new T.Mesh(small, solid(ORANGE)); center.scale.setScalar(.042);
    const halo = new T.Mesh(small, new T.MeshBasicMaterial({ color: BLUE, transparent: true, opacity: .16, depthWrite: false }));
    const ray = new T.Mesh(rod, solid(INK, 0)), gap = new T.Mesh(rod, solid(ORANGE)), point = new T.Mesh(small, solid(BLUE));
    ray.renderOrder = gap.renderOrder = point.renderOrder = center.renderOrder = 2.5; halo.renderOrder = 4;
    let shell = null, past = [], yaw = .62, tilt = .30, spin = 0, held = null, idle = 0;
    const near = q => { const o = V(q.o), d = V(q.d); return o.addScaledVector(d, V(q.x).sub(V(q.o)).dot(d)); };
    const ends = q => { const c = near(q), d = V(q.d); return [c.clone().addScaledVector(d, -1.75), c.clone().addScaledVector(d, 1.15)]; };

    const load = () => {
      world.clear(); past = [];
      const h = region.H, M = new T.Matrix4().set(...[0, 1, 2].flatMap(r => [...h[r].map(x => 3 * x), 0]), 0, 0, 0, 1);
      shell = new T.Group();
      for (const [s, m, order] of [[1, glass(2.1, .62, false), 3], [.72, glass(1.6, .10, true), 2], [.42, glass(1.4, .20, true), 2]]) {
        const e = new T.Mesh(ball, m), g = new T.Group(); e.scale.setScalar(s); e.renderOrder = order; g.add(e); g.matrixAutoUpdate = false; g.matrix.copy(M); shell.add(g);
      }
      const wire = new T.MeshBasicMaterial({ color: 0x2f63c4, transparent: true, opacity: .42, depthWrite: false });
      for (const axis of [0, 1, 2]) {
        const pts = Array.from({ length: 121 }, (_, i) => { const a = i / 120 * 2 * Math.PI, p = [0, 0, 0]; p[(axis + 1) % 3] = Math.cos(a); p[(axis + 2) % 3] = Math.sin(a); return V(p).applyMatrix4(M); });
        const ring = new T.Mesh(new T.TubeGeometry(new T.CatmullRomCurve3(pts.slice(0, -1), true), 240, .0042, 8, true), wire); ring.renderOrder = 3; shell.add(ring);
      }
      world.add(shell, center, ray, gap, point, halo);
      const pale = new T.MeshBasicMaterial({ color: 0x5b6578, transparent: true, opacity: .26, depthWrite: false }), faded = solid(0x4d93f2);
      region.queries.forEach(q => {
        const l = new T.Mesh(rod, pale), b = new T.Mesh(small, faded); between(l, ...ends(q), .0062); b.position.copy(V(q.x)); b.scale.setScalar(.030); l.renderOrder = b.renderOrder = 2.4; world.add(l, b); past.push([l, b]);
      });
      yaw = .62; tilt = .30; place();
    };
    const place = () => {
      const a = region.queries[before], b = region.queries[now], u = blend * blend * (3 - 2 * blend), mixv = (p, q) => p.clone().lerp(q, u);
      const [a0, a1] = ends(a), [b0, b1] = ends(b), hit = mixv(near(a), near(b));
      between(ray, mixv(a0, b0), mixv(a1, b1), .0135);
      const nearest = q => { const o = V(q.o), d = V(q.d); return o.addScaledVector(d, -V(q.o).dot(d)); };
      between(gap, new T.Vector3(), mixv(nearest(a), nearest(b)), .0105);
      point.position.copy(mixv(V(a.x), V(b.x))); point.scale.setScalar(.046);
      halo.position.copy(point.position); halo.scale.setScalar(.105);
      past.forEach(([l, s], i) => { l.visible = s.visible = i < now; });
      return hit;
    };
    const paint = () => {
      const w = host.clientWidth, h = host.clientHeight;
      if (!w) return;
      const size = renderer.getSize(new T.Vector2());
      if (size.x !== w || size.y !== h) renderer.setSize(w, h);
      camera.aspect = w / h; const reach = 6.1 / Math.min(1, camera.aspect * .85);
      camera.position.set(Math.sin(yaw) * Math.cos(tilt), Math.sin(tilt), Math.cos(yaw) * Math.cos(tilt)).multiplyScalar(reach); camera.lookAt(0, 0, 0); camera.updateProjectionMatrix();
      renderer.render(scene, camera);
    };
    let last = 0, running = false;
    const loop = t => {
      const dt = Math.min(.05, (t - last) / 1000 || 0); last = t;
      if (!held) { yaw += spin * dt; spin *= Math.exp(-3 * dt); idle += dt; if (!still && idle > 1.5) yaw += .16 * dt * Math.min(1, idle - 1.5); }
      place(); paint();
      running = visible; if (running) requestAnimationFrame(loop);
    };
    host.addEventListener('pointerdown', e => { held = [e.clientX, e.clientY, performance.now()]; spin = 0; idle = 0; host.setPointerCapture(e.pointerId); host.classList.add('held', 'used'); });
    host.addEventListener('pointermove', e => { if (!held) return; const dx = e.clientX - held[0], dy = e.clientY - held[1], t = performance.now(); yaw -= dx * .0085; tilt = Math.max(-.5, Math.min(1.25, tilt + dy * .0065)); spin = -dx * .0085 / Math.max(.008, (t - held[2]) / 1000) * .6; held = [e.clientX, e.clientY, t]; });
    host.addEventListener('keydown', e => { // rotate with the arrow keys
      const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, 1], ArrowDown: [0, -1] }[e.key];
      if (!d) return;
      e.preventDefault(); yaw += d[0] * .16; tilt = Math.max(-.5, Math.min(1.25, tilt + d[1] * .12)); spin = idle = 0; host.classList.add('used');
    });
    for (const n of ['pointerup', 'pointercancel']) host.addEventListener(n, () => { held = null; idle = 0; host.classList.remove('held'); });
    load();
    return { load, wake: () => { if (!running) { running = true; last = 0; requestAnimationFrame(loop); } } };
  }

  /* ---------- controls ---------- */
  const label = () => {
    const q = region.queries[now];
    slider.value = now; text('#region-count', `Query ${now + 1} of ${region.queries.length}`); text('#region-ec', q.ec.toFixed(1)); text('#region-ep', q.ep.toFixed(1));
    slider.setAttribute('aria-valuetext', `Query ${now + 1}. Gaussian center ${q.ec.toFixed(1)} pixels from the keypoint, ReCoLoc ${q.ep.toFixed(1)} pixels.`);
  };
  const go = i => {
    before = now; now = i; label();
    if (still) { blend = 1; before = now; drawPhoto(); stage && stage.wake(); return; }
    const start = performance.now(); blend = 0;
    const step = t => { if (now !== i) return; blend = Math.min(1, Math.max(0, (t - start) / 650)); drawPhoto(); if (blend < 1) requestAnimationFrame(step); };
    requestAnimationFrame(step);
  };
  const run = on => {
    if (on === playing) return;
    playing = on; card.classList.toggle('playing', on); button.setAttribute('aria-label', on ? 'Pause' : 'Play'); clearInterval(timer);
    if (on) timer = setInterval(() => go((now + 1) % region.queries.length), 1700);
  };
  tabs(document.querySelector('#regions'), REGIONS.map((r, i) => [i, r.label]), i => {
    region = REGIONS[i]; now = before = 0; blend = 1; slider.max = region.queries.length - 1; text('#region-scene', region.where); label(); drawPhoto(); stage && stage.load();
    if (playing) { run(false); run(true); }
  });
  slider.max = region.queries.length - 1; text('#region-scene', region.where); label();
  button.onclick = () => { wanted = !playing; run(wanted); };
  slider.oninput = () => { wanted = false; run(false); go(+slider.value); };
  new ResizeObserver(drawPhoto).observe(photo);
  new IntersectionObserver(([e], o) => {
    if (!e.isIntersecting) return;
    o.disconnect(); REGIONS.forEach(sprite);
    document.head.append(Object.assign(document.createElement('script'), { src: asset('js/three.min.js'), onload: () => { stage = build(); stage && visible && stage.wake(); }, onerror: () => host.classList.add('off') }));
  }, { rootMargin: '900px' }).observe(card);
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; run(visible && wanted); if (visible && stage) stage.wake(); }, { threshold: .25 }).observe(card);
}
