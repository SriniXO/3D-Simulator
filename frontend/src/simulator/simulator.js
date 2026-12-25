// The simulator: 3D view, physics, robot test, opening files and the photo button.
// It finds the elements that the React components draw by their id and fills them in itself.
// Importing this file starts it, once, so the page must be drawn first (see App.jsx).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { unzipSync } from 'three/addons/libs/fflate.module.js';
import RAPIER from '@dimforge/rapier3d-compat';
import { MATERIALS, VERDICT, TH, PARK } from './constants.js';
import { ROOMS } from './sampleRooms.js';

const $ = (id) => document.getElementById(id);
// Gravity, shaking and the robot push test are hidden for now. Add ?tests to the address to bring them back.
const TESTS = new URLSearchParams(location.search).has('tests');
if (!TESTS) {
  document.querySelector('[role=tablist]').hidden = true;
  for (const id of ['pause', 'slow', 'reset', 'settle']) $(id).hidden = true;
}
await RAPIER.init();

// ---------- Renderer ----------
// Built for weak computers: a frame is drawn only when something moved, and quality drops by itself if drawing is slow.
const view = $('view');
let renderer;
try { renderer = new THREE.WebGLRenderer({ antialias: true }); } catch (err) {
  $('cover').textContent = 'This browser could not start 3D graphics (WebGL). Turn on hardware acceleration in the browser settings, or try Chrome, Edge or Firefox.';
  throw err;
}
renderer.shadowMap.type = THREE.PCFShadowMap;
renderer.shadowMap.autoUpdate = false;
view.prepend(renderer.domElement);

const MAT_GREEN = 0x2c6e63;
const scene = new THREE.Scene();
scene.background = new THREE.Color(MAT_GREEN);
const camera = new THREE.PerspectiveCamera(50, 1, 0.05, 100);
const controls = new OrbitControls(camera, renderer.domElement);
controls.enableDamping = !matchMedia('(prefers-reduced-motion: reduce)').matches;
controls.maxDistance = 40;
let dirty = true;
controls.addEventListener('change', () => { dirty = true; });

scene.add(new THREE.HemisphereLight(0xffffff, 0x9aa59f, 1.7));
const sun = new THREE.DirectionalLight(0xffffff, 1.9);
sun.position.set(2.5, 6, 4);
sun.castShadow = true;
sun.shadow.mapSize.set(1024, 1024);
sun.shadow.bias = -0.0005; sun.shadow.normalBias = 0.02;
scene.add(sun);
const grid = new THREE.GridHelper(40, 40, 0x7fb5a9, 0x458578);   // 1 m squares, like a cutting mat
grid.position.y = -0.201;
scene.add(grid);

let lowPower = false, lowAuto = true;
try { const v = localStorage.getItem('roomtwin.low'); if (v !== null) { lowPower = v === '1'; lowAuto = false; } } catch { /* storage blocked */ }
function setQuality(low) {
  lowPower = low; $('low').checked = low;
  renderer.setPixelRatio(low ? Math.min(devicePixelRatio, 1) * 0.8 : Math.min(devicePixelRatio, 1.5));
  renderer.shadowMap.enabled = !low; sun.castShadow = !low;
  scene.traverse((o) => { if (o.material) o.material.needsUpdate = true; });
  resize();
}
function resize() {
  const w = view.clientWidth, h = view.clientHeight;
  if (!w || !h) return;
  renderer.setSize(w, h);
  camera.aspect = w / h;
  if (matched) camera.fov = photoFov();
  camera.updateProjectionMatrix();
  dirty = renderer.shadowMap.needsUpdate = true;
}
let matched = false;
new ResizeObserver(resize).observe(view);

// ---------- Physics ----------
const DT = 1 / 120;
const state = { g: 9.81, tilt: 0, shakeAmp: 0.02, shakeUntil: 0, quake: false, paused: false, slow: false, colors: true, phys: false };
const cfg = { speed: 0.25, depth: 0.10, forceLimit: 25, heightFrac: 0.6, nDirs: 8, repeats: 3 };
let live = null, currentScene = null, assets = { meshes: new Map(), photo: null }, results = null, lastRun = null, settleInfo = null, selected = -1;

// Checks and push tests run on a level floor; only the room on screen can be tilted.
const gravityVec = (g = state.g, tiltDeg = 0) => { const a = THREE.MathUtils.degToRad(tiltDeg); return { x: g * Math.sin(a), y: -g * Math.cos(a), z: 0 }; };
const mat = (c, extra = {}) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.85, ...extra });

// A .glb mesh for an object or furniture piece: named in its "mesh" field, or a file named like its label
// ("chair 1" finds chair_1.glb), or listed for that label in the SAM 3D notebook's scene_meshes.json.
// The mesh is only the look; physics keeps using the simple shape and size.
const slug = (s) => String(s).toLowerCase().replace(/[^a-z0-9]+/g, '_').replace(/^_|_$/g, '');
const fileSlug = (f) => slug(baseName(String(f)).replace(/\.glb$/i, ''));
function meshFor(o) {
  const named = typeof o.mesh === 'string' ? o.mesh : o.mesh?.file;
  let placed = assets.placements?.get(slug(o.label));   // from scene_meshes.json
  if (placed?.box) placed = null;                       // it only says where to draw the simple shape
  const src = assets.meshes.get(named ? fileSlug(named) : placed ? placed.file : slug(o.label));
  if (!src) return null;
  const inner = src.clone(true), mats = [];
  inner.traverse((n) => {
    if (!n.isMesh) return;
    const conv = (m) => { const c = mat(m.color?.getHex() ?? 0xffffff, { map: m.map ?? null, vertexColors: !!n.geometry.attributes.color, side: THREE.DoubleSide }); mats.push({ m: c, base: c.color.getHex(), map: c.map, vc: c.vertexColors }); return c; };
    n.material = Array.isArray(n.material) ? n.material.map(conv) : conv(n.material);
    if (!n.geometry.attributes.normal) n.geometry.computeVertexNormals();
    n.castShadow = n.receiveShadow = true;
  });
  const box = new THREE.Box3().setFromObject(inner), size = box.getSize(new THREE.Vector3()), mid = box.getCenter(new THREE.Vector3());
  if (!mats.length || !(size.y > 1e-6)) return null;
  const h = o.shape === 'sphere' ? o.size[0] : o.size[1];
  const g = new THREE.Group(); g.add(inner);
  g.rotation.y = -THREE.MathUtils.degToRad(o.yaw || 0);   // mesh axes are the room's axes: undo the shape's yaw
  if (placed?.at) {
    // Fitted to the photo already: true size, origin at its bottom centre, placed where it was measured.
    inner.position.set(placed.at[0] - o.position[0], placed.at[1] - o.position[1], placed.at[2] - o.position[2]);
  } else {
    // Stand it on the shape's base and match the measured height.
    inner.position.sub(new THREE.Vector3(mid.x, box.min.y, mid.z));
    g.scale.setScalar(h / size.y);
  }
  return { group: g, mats, height: h };
}

// SAM 3D notebook output: which mesh file belongs to which object, and where it was fitted.
// Box stand-ins (source "box_proxy") are skipped, so the simple shape shows instead.
function readMeshIndex(raw) {
  if (!Array.isArray(raw?.actors)) return null;
  const m = new Map();
  for (const a of raw.actors) {
    const f = a?.mesh?.file, label = a?.room_label ?? a?.label;
    if (typeof f !== 'string' || label == null) continue;
    if (a.mesh.source === 'box_proxy') {   // simple shape: only its height is used, so that it touches the drawn table, not the simple one
      const up = a.mesh.touch ? a.mesh.position_world?.[1] - a.position_world?.[1] : NaN;
      if (Math.abs(up) < 0.15) m.set(slug(label), { box: true, up, of: a.position_world });
      continue;
    }
    const p = a.mesh.position_world, at = Array.isArray(p) && p.length === 3 && p.every(Number.isFinite) ? p : null;
    m.set(slug(label), { file: fileSlug(f), at, of: a.position_world });
  }
  return m;
}

// Orange edges of the simple shape physics uses, drawn over a mesh so the two can be compared.
function physOutline(geom) {
  const l = new THREE.LineSegments(new THREE.EdgesGeometry(geom, 20), new THREE.LineBasicMaterial({ color: 0xff8a00, depthTest: false, transparent: true }));
  l.renderOrder = 10; l.userData.phys = true; l.visible = state.phys;
  return l;
}

// A kinematic part of the room (floor, walls, furniture). Kinematic so the room can be shaken.
// A chair is one solid box in the physics, so it would be pushed away by the bag that lies in it and by the hidden block
// that holds the bag up. These two sides therefore don't touch each other; both still touch everything else.
const CHAIR = 0x0002ffff, IN_CHAIR = 0x0001fffd;      // Rapier groups: what it is, then what it touches
function chairGroups(sceneData) {
  const blocks = (sceneData.furniture || []).filter((f) => f.hidden), groups = new Map();
  for (const b of blocks) {
    const inside = (o) => /^(arm)?chair$/.test(o.class || '') && o.shape === 'box' &&
      Math.abs(o.position[0] - b.position[0]) < o.size[0] / 2 && Math.abs(o.position[2] - b.position[2]) < o.size[2] / 2;
    const chairs = (sceneData.objects || []).filter(inside);
    if (!chairs.length) continue;
    groups.set(b, IN_CHAIR);
    for (const o of sceneData.objects) if (o.support === b.label) groups.set(o, IN_CHAIR);
    for (const c of chairs) groups.set(c, CHAIR);
  }
  return groups;
}

function addRoomBody(S, position, yawDeg, parts, color, skin = null, touches = 0xffffffff) {
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, THREE.MathUtils.degToRad(yawDeg || 0), 0));
  const body = S.world.createRigidBody(
    RAPIER.RigidBodyDesc.kinematicPositionBased()
      .setTranslation(position[0], position[1], position[2])
      .setRotation({ x: q.x, y: q.y, z: q.z, w: q.w }));
  const group = new THREE.Group();
  for (const p of parts) {
    const [w, h, d] = p.size;
    S.world.createCollider(RAPIER.ColliderDesc.cuboid(w / 2, h / 2, d / 2).setTranslation(...p.offset).setFriction(0.6).setCollisionGroups(touches), body);
    if (S.render && !skin && p.visible !== false) {
      const m = new THREE.Mesh(new THREE.BoxGeometry(w, h, d), mat(p.color ?? color));
      m.position.set(...p.offset);
      m.castShadow = true; m.receiveShadow = true;
      group.add(m);
    }
  }
  if (skin) {
    group.add(skin.group); S.meshCount++;
    for (const p of parts) if (p.visible !== false) {
      const geom = new THREE.BoxGeometry(...p.size), l = physOutline(geom); geom.dispose();
      l.position.set(...p.offset); group.add(l);
    }
  }
  group.position.set(...position); group.quaternion.copy(q);
  if (S.render) S.group.add(group);
  S.roomParts.push({ body, handle: body.handle, base: new THREE.Vector3(...position), group });
}

function furnitureParts(f) {
  const [w, h, d] = f.size, t = 0.02;
  if (f.kind === 'table') {
    const legs = [], lx = w / 2 - 0.05, lz = d / 2 - 0.05;
    for (const sx of [-1, 1]) for (const sz of [-1, 1])
      legs.push({ size: [0.05, h - 0.04, 0.05], offset: [sx * lx, (h - 0.04) / 2, sz * lz] });
    return [{ size: [w, 0.04, d], offset: [0, h - 0.02, 0] }, ...legs];
  }
  if (f.kind === 'shelf') {
    const parts = [
      { size: [t, h, d], offset: [-w / 2 + t / 2, h / 2, 0] },
      { size: [t, h, d], offset: [w / 2 - t / 2, h / 2, 0] },
      { size: [w, h, t], offset: [0, h / 2, -d / 2 + t / 2] },
      { size: [w, t, d], offset: [0, h - t / 2, 0] },
    ];
    for (const b of (f.boards || [])) parts.push({ size: [w - 2 * t, t, d - t], offset: [0, b - t / 2, t / 2] });
    return parts;
  }
  return [{ size: [w, h, d], offset: [0, h / 2, 0], visible: !f.hidden }]; // plain box; hidden = holds something up inside a chair
}

function hexColor(c, fallback) {
  if (c == null) return fallback;
  try { return new THREE.Color(c).getHex(); } catch { return fallback; }
}

function createSim(sceneData, render, gMag = state.g) {
  const S = { world: new RAPIER.World(gravityVec(gMag)), roomParts: [], items: [], meshCount: 0, time: 0, render, group: new THREE.Group(), push: null };
  S.world.timestep = DT;
  const R = sceneData.room || { width: 6, depth: 5, height: 2.8 };
  const W = R.width, D = R.depth, H = R.height, T = 0.2;
  addRoomBody(S, [0, 0, 0], 0, [
    { size: [W + 2 * T, T, D + 2 * T], offset: [0, -T / 2, 0], color: 0xd9cdb8 },
    { size: [W, H, T], offset: [0, H / 2, -D / 2 - T / 2], color: 0xe9edea },
    { size: [T, H, D], offset: [-W / 2 - T / 2, H / 2, 0], color: 0xdfe5e1 },
    { size: [T, H, D], offset: [W / 2 + T / 2, H / 2, 0], visible: false },
    { size: [W, H, T], offset: [0, H / 2, D / 2 + T / 2], visible: false },
    { size: [W, T, D], offset: [0, H + T / 2, 0], visible: false },
  ], 0x555555);
  const groups = chairGroups(sceneData);
  for (const f of sceneData.furniture || [])
    addRoomBody(S, f.position, f.yaw, furnitureParts(f), hexColor(f.color, f.kind === 'shelf' ? 0xa98d6b : 0xb89b78), render && !f.hidden ? meshFor(f) : null, groups.get(f));
  for (const o of sceneData.objects || []) addObject(S, o, groups.get(o));
  // The virtual robot fingertip: a kinematic ball, parked far below the floor until a push starts.
  const pb = S.world.createRigidBody(RAPIER.RigidBodyDesc.kinematicPositionBased().setTranslation(PARK.x, PARK.y, PARK.z));
  S.probe = { body: pb, handle: pb.handle, collider: null, r: 0 };
  setProbeRadius(S, 0.02);
  if (render) S.probe.mesh = makeProbeMesh();
  return S;
}

function setProbeRadius(S, r) {
  if (S.probe.collider && Math.abs(S.probe.r - r) < 1e-6) return;
  if (S.probe.collider) S.world.removeCollider(S.probe.collider, false);
  S.probe.collider = S.world.createCollider(
    RAPIER.ColliderDesc.ball(r).setFriction(0.3).setRestitution(0)
      .setActiveEvents(RAPIER.ActiveEvents.CONTACT_FORCE_EVENTS).setContactForceEventThreshold(0), S.probe.body);
  S.probe.r = r;
  if (S.probe.mesh) S.probe.mesh.scale.setScalar(r / 0.02);
}

function makeProbeMesh() {
  const g = new THREE.Group();
  const tip = new THREE.Mesh(new THREE.SphereGeometry(0.02, 20, 14), mat(0xff7a1a, { emissive: 0x552200 }));
  const rod = new THREE.Mesh(new THREE.CylinderGeometry(0.008, 0.008, 0.34, 12), mat(0xc9ced6, { metalness: 0.5, roughness: 0.4 }));
  rod.rotation.x = Math.PI / 2; rod.position.z = 0.19;   // arm points back along +z, the group is turned to face the push
  const wrist = new THREE.Mesh(new THREE.BoxGeometry(0.06, 0.06, 0.06), mat(0x30343b));
  wrist.position.z = 0.38;
  for (const m of [tip, rod, wrist]) { m.castShadow = true; g.add(m); }
  g.visible = false;
  scene.add(g);
  return g;
}

function addObject(S, o, touches = 0xffffffff) {
  const m = MATERIALS[o.class] || MATERIALS.default;
  const [px, py, pz] = o.position;
  let colDesc, geom, halfH, volume, h;
  if (o.shape === 'sphere') {
    const r = o.size[0] / 2; halfH = r; h = 2 * r; volume = 4 / 3 * Math.PI * r ** 3;
    colDesc = RAPIER.ColliderDesc.ball(r); if (S.render) geom = new THREE.SphereGeometry(r, 24, 16);
  } else if (o.shape === 'cylinder') {
    const r = o.size[0] / 2; h = o.size[1]; halfH = h / 2; volume = Math.PI * r * r * h;
    colDesc = RAPIER.ColliderDesc.cylinder(h / 2, r); if (S.render) geom = new THREE.CylinderGeometry(r, r, h, 24);
  } else {
    const [w, hh, d] = o.size; h = hh; halfH = hh / 2; volume = w * hh * d;
    colDesc = RAPIER.ColliderDesc.cuboid(w / 2, hh / 2, d / 2); if (S.render) geom = new THREE.BoxGeometry(w, hh, d);
  }
  const mass = o.mass ?? m.density * volume;
  const friction = o.friction ?? m.friction;
  colDesc.setDensity(mass / volume).setFriction(friction).setRestitution(o.restitution ?? m.restitution).setCollisionGroups(touches);
  const q = new THREE.Quaternion().setFromEuler(new THREE.Euler(0, THREE.MathUtils.degToRad(o.yaw || 0), 0));
  const body = S.world.createRigidBody(
    RAPIER.RigidBodyDesc.dynamic().setTranslation(px, py + halfH + 0.001, pz)
      .setRotation({ x: q.x, y: q.y, z: q.z, w: q.w }).setCcdEnabled(true));
  const collider = S.world.createCollider(colDesc, body);
  const it = { o, body, handle: body.handle, colHandle: collider.handle, mass, friction, halfH, h, shape: o.shape,
               start: new THREE.Vector3(px, py + halfH + 0.001, pz), status: 'resting', worst: 'resting' };
  if (S.render) {
    const skin = meshFor(o);
    let mesh;
    if (skin) {
      mesh = new THREE.Group(); skin.group.position.y = -halfH; mesh.add(skin.group, physOutline(geom));
      geom.dispose(); S.meshCount++;
      it.mats = skin.mats;
    } else {
      const baseColor = hexColor(o.color, m.color);
      geom.translate(0, assets.placements?.get(slug(o.label))?.up ?? 0, 0);   // only the look, physics keeps its own height
      mesh = new THREE.Mesh(geom, mat(baseColor));
      mesh.castShadow = mesh.receiveShadow = true;
      it.mats = [{ m: mesh.material, base: baseColor }];
    }
    mesh.userData.item = it;
    mesh.position.set(px, py + halfH + 0.001, pz); mesh.quaternion.copy(q);
    S.group.add(mesh);
    it.mesh = mesh;
  }
  S.items.push(it);
}

// Rebuild JS handles after World.restoreSnapshot (handles survive, objects don't).
function rebind(base, world) {
  return {
    world, time: base.S.time, render: false, push: null,
    roomParts: base.S.roomParts.map((p) => ({ body: world.getRigidBody(p.handle), handle: p.handle, base: p.base })),
    items: base.S.items.map((it) => ({ ...it, body: world.getRigidBody(it.handle) })),
    probe: { body: world.getRigidBody(base.S.probe.handle), handle: base.S.probe.handle, collider: world.getCollider(base.S.probe.collider.handle), r: base.S.probe.r },
  };
}

// ---------- Pose helpers ----------
// Falls are measured at an object's lowest point, not its centre: a tall lamp tipping over on the floor
// lowers its centre a lot but hasn't fallen off anything.
const _q = new THREE.Quaternion(), _v = new THREE.Vector3();
function upOf(body, out = new THREE.Vector3()) {
  const r = body.rotation(); _q.set(r.x, r.y, r.z, r.w);
  return out.set(0, 1, 0).applyQuaternion(_q);
}
function poseOf(it) {
  const p = it.body.translation();
  return { p: new THREE.Vector3(p.x, p.y, p.z), up: upOf(it.body), bottom: p.y - vertExtent(it) };
}
const angleDeg = (a, b) => THREE.MathUtils.radToDeg(Math.acos(THREE.MathUtils.clamp(a.dot(b), -1, 1)));

// Distance from the object's centre to its surface along horizontal unit vector u (where a push
// aimed at the centre first touches it).
function surfaceDist(it, u) {
  const r = it.body.rotation(); _q.set(r.x, r.y, r.z, r.w);
  const o = it.o, axes = [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 1, 0), new THREE.Vector3(0, 0, 1)].map((a) => a.applyQuaternion(_q));
  if (o.shape === 'sphere') return o.size[0] / 2;
  if (o.shape === 'cylinder') {
    const c = Math.abs(u.dot(axes[1])), rad = o.size[0] / 2, hh = o.size[1] / 2;
    return Math.min(c < 1e-6 ? Infinity : hh / c, c > 1 - 1e-6 ? Infinity : rad / Math.sqrt(1 - c * c));
  }
  const half = o.size.map((x) => x / 2);
  return Math.min(...axes.map((a, i) => { const c = Math.abs(u.dot(a)); return c < 1e-6 ? Infinity : half[i] / c; }));
}
function vertExtent(it) {   // half height of the posed object along world y
  const r = it.body.rotation(); _q.set(r.x, r.y, r.z, r.w);
  const o = it.o, ay = new THREE.Vector3(0, 1, 0).applyQuaternion(_q);
  if (o.shape === 'sphere') return o.size[0] / 2;
  if (o.shape === 'cylinder') { const c = Math.abs(ay.y); return o.size[0] / 2 * Math.sqrt(Math.max(0, 1 - c * c)) + o.size[1] / 2 * c; }
  const ax = new THREE.Vector3(1, 0, 0).applyQuaternion(_q), az = new THREE.Vector3(0, 0, 1).applyQuaternion(_q);
  const [w, h, d] = o.size;
  return Math.abs(ax.y) * w / 2 + Math.abs(ay.y) * h / 2 + Math.abs(az.y) * d / 2;
}

const DIR_NAMES = ['front', 'front-right', 'right', 'back-right', 'back', 'back-left', 'left', 'front-left'];
function direction(k, n) {
  const idx = k * (8 / n), a = idx * Math.PI / 4;
  const from = new THREE.Vector3(Math.sin(a), 0, Math.cos(a));   // front = +z (camera side), right = +x
  return { name: DIR_NAMES[idx], angle: idx * 45, from, push: from.clone().negate() };
}

// Plan one push of item idx from direction k: returns {blocked:true} or a plan for the probe.
function planPush(S, idx, k, n, c = cfg) { return planPushDir(S, idx, direction(k, n), c); }
function planPushDir(S, idx, dir, c = cfg) {
  const it = S.items[idx];
  const { p } = poseOf(it);
  const hv = vertExtent(it), hgt = 2 * hv, bottom = p.y - hv;
  const r = THREE.MathUtils.clamp(0.4 * hgt, 0.006, 0.02);
  const y = Math.max(bottom + c.heightFrac * hgt, bottom + r + 0.004);
  setProbeRadius(S, r);
  const ball = new RAPIER.Ball(r * 0.9), rot = { x: 0, y: 0, z: 0, w: 1 };
  const overlaps = (q, flags, exclude) => {
    let hit = false;
    S.world.intersectionsWithShape({ x: q.x, y: q.y, z: q.z }, rot, ball, () => { hit = true; return false; }, flags, undefined, undefined, exclude);
    return hit;
  };
  const centre = new THREE.Vector3(p.x, y, p.z), surf = surfaceDist(it, dir.from) + r;
  // The robot can't start inside, or move through, walls and furniture. If a neighbouring object sits
  // where the fingertip would start, start closer (down to 5 mm); if it still doesn't fit, the side is blocked.
  let why = 'wall or furniture';
  for (const gap of [TH.approachGap, 0.03, 0.015, 0.005]) {
    const start = centre.clone().addScaledVector(dir.from, surf + gap);
    let fixedHit = false; why = 'wall or furniture';
    for (let s = 0; s <= 4 && !fixedHit; s++)
      fixedHit = overlaps(start.clone().addScaledVector(dir.push, gap * s / 4), RAPIER.QueryFilterFlags.EXCLUDE_DYNAMIC, S.probe.body);
    // The arm reaches in horizontally from the same side: it needs ~35 cm of free space behind the fingertip.
    const armBall = new RAPIER.Ball(0.01);
    for (let s = 0.04; s <= 0.35 && !fixedHit; s += 0.03) {
      const q = start.clone().addScaledVector(dir.from, s);
      S.world.intersectionsWithShape({ x: q.x, y: q.y, z: q.z }, rot, armBall, () => { fixedHit = true; return false; }, RAPIER.QueryFilterFlags.EXCLUDE_DYNAMIC, undefined, undefined, S.probe.body);
      if (fixedHit) why = 'no room for the arm';
    }
    if (fixedHit) { if (why !== 'no room for the arm') why = 'wall or furniture'; break; }
    if (overlaps(start, RAPIER.QueryFilterFlags.EXCLUDE_FIXED | RAPIER.QueryFilterFlags.EXCLUDE_KINEMATIC, it.body)) { why = 'neighbouring object'; continue; }
    return { blocked: false, dir, idx, r, start, travel: gap + c.depth, speed: c.speed, limit: c.forceLimit, done: false };
  }
  return { blocked: true, why, dir, idx };
}

// The fingertip advances at a fixed speed until it is `travel` past its start, or until the push force
// stays above the robot's force limit (then it stops where it is, like a force-limited robot would),
// holds, backs off, and parks.
function startPush(S, P) {
  Object.assign(P, { adv: 0, phase: 'advance', phaseT: 0, forces: [], touchedOther: false, contactSteps: 0, over: 0, stalled: false, stallForce: 0, limit: P.limit ?? cfg.forceLimit });
  S.push = P;
  S.probe.body.setTranslation({ x: P.start.x, y: P.start.y, z: P.start.z }, true);
  S.probe.body.setNextKinematicTranslation({ x: P.start.x, y: P.start.y, z: P.start.z });
  for (const it of S.items) it.body.wakeUp();
}
function stepProbe(S) {
  const P = S.push; if (!P || P.done) return;
  if (P.phase === 'advance') {
    if (P.stalled || P.adv >= P.travel) { P.phase = 'hold'; P.phaseT = 0; }
    else P.adv = Math.min(P.travel, P.adv + P.speed * DT);
  }
  if (P.phase === 'hold' && (P.phaseT += DT) > TH.holdSec) { P.phase = 'retract'; P.phaseT = 0; P.retractFrom = P.adv; }
  if (P.phase === 'retract') {
    P.adv -= P.speed * DT;
    if (P.retractFrom - P.adv >= TH.retract) { P.done = true; P.doneAt = S.time; S.probe.body.setTranslation(PARK, false); S.probe.body.setNextKinematicTranslation(PARK); return; }
  }
  const q = P.start.clone().addScaledVector(P.dir.push, P.adv);
  S.probe.body.setNextKinematicTranslation({ x: q.x, y: q.y, z: q.z });
}
// Read the contact forces on the fingertip after a step; decide whether the robot stalls.
function readProbeForces(S) {
  const P = S.push, probeCol = S.probe.collider.handle, target = S.items[P.idx].colHandle;
  let total = 0;
  S.queue.drainContactForceEvents((e) => {
    const a = e.collider1(), b = e.collider2();
    if (a !== probeCol && b !== probeCol) return;
    const f = e.totalForceMagnitude(), other = a === probeCol ? b : a;
    total += f;
    if (other === target) P.forces.push(f); else P.touchedOther = true;
  });
  if (P.phase !== 'advance' || total <= 0) { P.over = 0; return; }
  // Skip the first touch (a one-step impulse spike), then stop after 3 steps in a row above the limit.
  if (++P.contactSteps >= 2 && total > P.limit) { if (++P.over >= 3) { P.stalled = true; P.stallForce = total; } }
  else P.over = 0;
}

// ---------- Stepping ----------
const SHAKE_HZ = 2.5;
function stepSim(S, A) {
  const t = S.time, w = 2 * Math.PI * SHAKE_HZ;
  if (A > 0 || S.wasShaking) {
    const off = A > 0 ? new THREE.Vector3(A * Math.sin(w * t), A * 0.25 * Math.sin(2.1 * w * t), A * Math.sin(0.8 * w * t + 1.3)) : new THREE.Vector3();
    for (const p of S.roomParts) { const x = p.base.clone().add(off); p.body.setNextKinematicTranslation({ x: x.x, y: x.y, z: x.z }); }
    if (A > 0) for (const it of S.items) it.body.wakeUp();
    S.wasShaking = A > 0;
  }
  stepProbe(S);
  rollingResistance(S);
  if (S.push && !S.push.done) {
    S.queue ??= new RAPIER.EventQueue(true);
    S.world.step(S.queue);
    readProbeForces(S);
  } else S.world.step();
  S.time += DT;
}

// Rapier has no rolling resistance, so a ball would roll forever. While a ball rolls on a surface (not flying),
// slow it by a constant c_rr * g, keeping it rolling without slipping. c_rr = 0.015 is a ball on a hard floor.
const C_RR = 0.015;
function rollingResistance(S) {
  for (const it of S.items) {
    if (it.shape !== 'sphere' || it.body.isSleeping()) continue;
    const v = it.body.linvel();
    if (Math.abs(v.y) > 0.05) continue;
    const sp = Math.hypot(v.x, v.z);
    if (sp < 1e-4) continue;
    const ns = Math.max(0, sp - C_RR * Math.abs(S.world.gravity.y) * DT), f = ns / sp, r = it.o.size[0] / 2;
    it.body.setLinvel({ x: v.x * f, y: v.y, z: v.z * f }, true);
    const w = it.body.angvel();
    it.body.setAngvel({ x: v.z * f / r, y: w.y, z: -v.x * f / r }, true);
  }
}

// ---------- Does the rebuilt room stay still on its own? ----------
function settleCheck(sceneData) {
  const S = createSim(sceneData, false);
  for (let i = 0; i < Math.round(3 / DT); i++) stepSim(S, 0);
  const moved = [];
  for (const [index, it] of S.items.entries()) {
    const { p, up, bottom } = poseOf(it);
    const dh = Math.hypot(p.x - it.start.x, p.z - it.start.z), dv = it.start.y - it.halfH - bottom, tilt = angleDeg(up, new THREE.Vector3(0, 1, 0));
    if (dh > TH.settleMoveH || dv > TH.settleMoveV || (it.shape !== 'sphere' && tilt > TH.settleTilt))
      moved.push({ index, label: it.o.label, slid_m: +dh.toFixed(3), drop_m: +dv.toFixed(3), tilt_deg: +tilt.toFixed(1) });
  }
  const out = { seconds: 3, objects: S.items.length, at_rest: S.items.length - moved.length, moved };
  S.world.free();
  return out;
}

// ---------- The push test ----------
function prepareBase(sceneData) {
  const S = createSim(sceneData, false);
  for (let i = 0; i < Math.round(TH.settleSec / DT); i++) stepSim(S, 0);
  const baseline = S.items.map((it) => poseOf(it));
  return { S, baseline, snap: S.world.takeSnapshot() };
}

function median(a) { if (!a.length) return 0; const s = [...a].sort((x, y) => x - y); return s[Math.floor(s.length / 2)]; }

function runPush(base, idx, k, n, c = cfg) {
  const world = RAPIER.World.restoreSnapshot(base.snap);
  world.timestep = DT;
  const S = rebind(base, world);
  const dir = direction(k, n);
  let P = planPushDir(S, idx, dir, c);
  if (P.blocked) { world.free(); return { from: dir.name, angle_deg: dir.angle, outcome: 'blocked', blocked_by: P.why, knocked: [] }; }
  const it = S.items[idx], b0 = base.baseline[idx];
  let maxTilt = 0, peakSpeed = 0, stalled = false, stalledFirst = false, touchedOther = false, pushesDone = 0;
  const forces = [];
  // The same side is pushed `repeats` times in a row (each push starts from where the last one left the object),
  // because repeated touches add up: an object nudged 10 cm three times has moved 30 cm.
  for (let rep = 0; rep < (c.repeats || 1); rep++) {
    if (rep > 0) {
      if (stalled || b0.bottom - poseOf(it).bottom > TH.fallDrop) break;
      P = planPushDir(S, idx, dir, c);
      if (P.blocked) break;
    }
    startPush(S, P);
    pushesDone++;
    const maxSteps = Math.round((P.travel / P.speed + TH.holdSec + TH.retract / P.speed + TH.afterSec) / DT);
    // Watch for TH.afterSec after the push; if the object is still rolling or sliding, keep watching (up to 4 s more).
    for (let i = 0; i < maxSteps + Math.round(4 / DT); i++) {
      stepSim(S, 0);
      const v = it.body.linvel();
      if (i >= maxSteps && Math.hypot(v.x, v.z) < 0.02) break;
      peakSpeed = Math.max(peakSpeed, Math.hypot(v.x, v.y, v.z));
      maxTilt = Math.max(maxTilt, angleDeg(upOf(it.body, _v), b0.up));
      if (P.done && i % 12 === 0 && S.items.every((x) => x.body.isSleeping() || Math.hypot(...Object.values(x.body.linvel())) < 0.005)) break;
    }
    forces.push(...P.forces.slice(rep === 0 ? 0 : 1));
    touchedOther ||= P.touchedOther;
    // A stall on the first push means the robot couldn't move it; a stall on a later push just means the
    // object has now been pushed up against something, so the robot stops repeating.
    if (P.stalled) { stalled = true; if (rep === 0) stalledFirst = true; }
  }
  const vEnd = it.body.linvel(), endSpeed = Math.hypot(vEnd.x, vEnd.y, vEnd.z);
  const { p, up, bottom } = poseOf(it);
  const slide = Math.hypot(p.x - b0.p.x, p.z - b0.p.z), drop = b0.bottom - bottom, finalTilt = angleDeg(up, b0.up);
  const fell = drop > TH.fallDrop;
  const tipped = !fell && it.shape !== 'sphere' && finalTilt > TH.tipDeg;
  const knocked = [];
  S.items.forEach((x, j) => {
    if (j === idx) return;
    const q = poseOf(x), bj = base.baseline[j];
    const dj = bj.bottom - q.bottom, tj = angleDeg(q.up, bj.up);
    if (dj > TH.fallDrop) knocked.push({ label: x.o.label, what: 'fell' });
    else if (x.shape !== 'sphere' && tj > TH.tipDeg) knocked.push({ label: x.o.label, what: 'tipped' });
  });
  const touched = forces.length > 0;
  const force = median(forces.slice(1, 16));
  // A stalled robot is "too heavy" when sliding this object alone would take a good share of the force limit;
  // otherwise the object was pushed into a wall, furniture or a row of other objects ("jammed").
  const slideForce = it.friction * it.mass * Math.abs(S.world.gravity.y);
  // "Away" = clearly further than the robot itself moved it (push depth x pushes) plus TH.rollAway.
  const rolledAway = slide > c.depth * pushesDone + TH.rollAway || (it.shape === 'sphere' && endSpeed > 0.05);
  let outcome;
  if (!touched && !knocked.length && slide < 0.005) outcome = touchedOther ? 'hit other first' : 'missed';
  else if (fell) outcome = 'fell';
  else if (knocked.some((x) => x.what === 'fell')) outcome = 'knocked other off';
  else if (tipped) outcome = 'tipped';
  else if (knocked.length) outcome = 'tipped other';
  else if (rolledAway) outcome = it.shape === 'sphere' ? 'rolled away' : 'slid away';
  else if (stalledFirst) outcome = slideForce >= 0.5 * c.forceLimit ? 'stall' : 'jammed';
  else if (slide > 0.01 || (it.shape === 'sphere' && slide > 0.005)) outcome = it.shape === 'sphere' ? 'rolled' : 'slid';
  else outcome = 'held';
  S.queue?.free(); world.free();
  return {
    from: dir.name, angle_deg: dir.angle, outcome,
    push_force_N: +force.toFixed(1), slide_m: +slide.toFixed(3), max_tilt_deg: +maxTilt.toFixed(1), final_tilt_deg: +finalTilt.toFixed(1),
    drop_m: +Math.max(0, drop).toFixed(3), end_speed_mps: +endSpeed.toFixed(2), robot_stopped: stalled, pushes: pushesDone, peak_speed_mps: +peakSpeed.toFixed(2), impact_J: +(0.5 * it.mass * peakSpeed ** 2).toFixed(2),
    knocked,
  };
}

function scoreObject(it, dirs, unstable, c = cfg) {
  const reach = dirs.filter((d) => !['blocked', 'missed', 'hit other first'].includes(d.outcome));
  const moving = reach.filter((d) => d.outcome !== 'stall' && d.outcome !== 'jammed');
  const n = dirs.length, cnt = (f) => dirs.filter(f).length;
  const reasons = [];
  let verdict;
  if (!reach.length) { verdict = 'unreach'; reasons.push(`no side reachable (${cnt((d) => d.blocked_by === 'wall or furniture')} blocked by walls or furniture, ${cnt((d) => d.outcome !== 'blocked' || d.blocked_by !== 'wall or furniture')} by neighbouring objects)`); }
  else if (!moving.length && reach.some((d) => d.outcome === 'stall')) { verdict = 'heavy'; reasons.push(`needs ${Math.min(...reach.filter((d) => d.outcome === 'stall').map((d) => d.push_force_N)).toFixed(0)} N or more, limit ${c.forceLimit} N`); }
  else if (!moving.length) { verdict = 'unreach'; reasons.push('every reachable side pushes it into a wall, furniture or other objects'); }
  else {
    const nf = cnt((d) => d.outcome === 'fell'), nk = cnt((d) => d.outcome === 'knocked other off');
    const nt = cnt((d) => d.outcome === 'tipped'), nto = cnt((d) => d.outcome === 'tipped other');
    if (nf || nk) {
      verdict = 'fall';
      if (nf) reasons.push(`falls off when pushed from ${dirs.filter((d) => d.outcome === 'fell').map((d) => d.from).join(', ')}`);
      if (nk) reasons.push(`knocks off ${[...new Set(dirs.flatMap((d) => d.knocked.filter((x) => x.what === 'fell').map((x) => x.label)))].join(', ')}`);
    } else if (nt || nto) {
      verdict = 'tip';
      if (nt) reasons.push(`tips over when pushed from ${dirs.filter((d) => d.outcome === 'tipped').map((d) => d.from).join(', ')}`);
      if (nto) reasons.push(`tips ${[...new Set(dirs.flatMap((d) => d.knocked.map((x) => x.label)))].join(', ')}`);
    } else if (cnt((d) => d.outcome === 'rolled away' || d.outcome === 'slid away')) {
      verdict = 'roll';
      const ds = dirs.filter((d) => d.outcome === 'rolled away' || d.outcome === 'slid away');
      reasons.push(`${it.shape === 'sphere' ? 'rolls' : 'slides'} away (up to ${Math.max(...ds.map((d) => d.slide_m)).toFixed(1)} m${ds.some((d) => d.end_speed_mps > 0.05) ? ', still rolling after 6 s' : ''}) when pushed from ${ds.map((d) => d.from).join(', ')}`);
    } else {
      verdict = 'safe';
      const ms = Math.max(...moving.map((d) => d.slide_m));
      reasons.push(ms > 0.01 ? `${it.shape === 'sphere' ? 'rolls' : 'slides'} up to ${(ms * 100).toFixed(0)} cm` : 'barely moves');
    }
    const stalls = cnt((d) => d.outcome === 'stall'), jams = cnt((d) => d.outcome === 'jammed');
    if (stalls) reasons.push(`too heavy from ${stalls}/${n} sides`);
    if (jams) reasons.push(`jams against something from ${jams}/${n} sides`);
  }
  const blocked = cnt((d) => d.outcome === 'blocked');
  if (blocked && verdict !== 'unreach') reasons.push(`${blocked}/${n} sides blocked`);
  if (unstable) reasons.push('moved on its own before any push (check the reconstruction)');
  const okDirs = moving.filter((d) => ['slid', 'rolled', 'held'].includes(d.outcome)).sort((a, b) => a.slide_m - b.slide_m || a.max_tilt_deg - b.max_tilt_deg);
  const worst = [...dirs].sort((a, b) => severity(b) - severity(a))[0];
  return {
    verdict, reasons,
    safest_direction: okDirs[0]?.from ?? null,
    worst_direction: worst?.from ?? null,
    push_force_N_median: +median(reach.map((d) => d.push_force_N)).toFixed(1),
    max_slide_m: moving.length ? Math.max(...moving.map((d) => d.slide_m)) : 0,
    max_tilt_deg: moving.length ? Math.max(...moving.map((d) => d.max_tilt_deg)) : 0,
    max_impact_J: moving.length ? Math.max(...moving.map((d) => d.impact_J)) : 0,
  };
}
function severity(d) {
  return { 'fell': 6, 'knocked other off': 5, 'tipped': 4, 'tipped other': 3, 'rolled away': 2.5, 'slid away': 2.5, 'stall': 2, 'jammed': 2, 'slid': 1 + d.slide_m, 'rolled': 1 + d.slide_m, 'held': 1 }[d.outcome] ?? 0;
}

let running = null;   // the push test in progress, so it can be stopped
async function runAll(sceneData, c, job, onProgress = () => {}) {
  const t0 = performance.now();
  const base = prepareBase(sceneData);
  const n = c.nDirs, out = [], total = base.S.items.length;
  const unstable = new Set((settleInfo?.moved || []).map((m) => m.index));
  let lastYield = performance.now();
  for (let i = 0; i < total; i++) {
    const it = base.S.items[i], dirs = [];
    for (let k = 0; k < n; k++) {
      dirs.push(runPush(base, i, k, n, c));
      if (performance.now() - lastYield > 30) {   // let the page breathe
        onProgress((i + (k + 1) / n) / total);
        await new Promise((r) => setTimeout(r, 0));
        lastYield = performance.now();
        if (job.stop) { base.S.world.free(); return null; }
      }
    }
    out.push({ index: i, label: it.o.label, class: it.o.class ?? null, shape: it.shape, mass_kg: +it.mass.toFixed(3), friction: it.friction,
               position: it.o.position, support: it.o.support ?? null, ...scoreObject(it, dirs, unstable.has(i), c), directions: dirs });
  }
  base.S.world.free();
  return { results: out, seconds: (performance.now() - t0) / 1000 };
}

// ---------- The room on screen ----------
function dispose(obj) {
  obj.traverse((o) => { if (o.isMesh || o.isLine) { for (const m of [o.material].flat()) m.dispose(); if (!o.userData.shared) o.geometry.dispose(); } });
  scene.remove(obj);
}
function buildWorld() {
  if (live) { dispose(live.group); dispose(live.probe.mesh); live.queue?.free(); live.world.free(); }
  live = createSim(currentScene, true);
  live.world.gravity = gravityVec(state.g, state.tilt);
  state.shakeUntil = 0;   // a new or reset world starts its clock at 0
  setQuake(false);
  scene.add(live.group);
  const r = Math.max(currentScene.room.width, currentScene.room.depth) * 0.75 + 0.5;
  Object.assign(sun.shadow.camera, { left: -r, right: r, top: r, bottom: -r, near: 0.1, far: 20 + r });
  sun.position.set(0.4, 1, 0.65).multiplyScalar(r + 3);
  sun.shadow.camera.updateProjectionMatrix();
  applyColors();
  $('log').replaceChildren(); $('logEmpty').hidden = false;
}
function resetRoom() { buildWorld(); renderTable(); }

function leaveMatch() {
  if (!matched) return;
  matched = false;
  camera.fov = 50; camera.updateProjectionMatrix();
  $('match').setAttribute('aria-pressed', 'false'); $('match').textContent = 'Stand where the photo was taken';
  $('fadeBox').hidden = $('ghost').hidden = true;
  controls.target.copy(camera.position).add(new THREE.Vector3(0, 0, -2.5).applyQuaternion(camera.quaternion));
  dirty = true;
}
function wholeRoom() {
  leaveMatch();
  const R = currentScene.room, w = R.width / 2, d = R.depth / 2, h = R.height;
  controls.target.set(0, h * 0.2, 0);
  // Back off until the room fits the narrower of the two view angles.
  const radius = Math.hypot(w, d, h / 2), v = THREE.MathUtils.degToRad(camera.fov / 2), hor = Math.atan(Math.tan(v) * camera.aspect);
  const dist = Math.min(38, radius / Math.sin(Math.min(v, hor)) * 1.02);
  camera.position.copy(controls.target).add(new THREE.Vector3(0.45, 0.62, 1).normalize().multiplyScalar(dist));
  controls.update(); dirty = true;
}
// The photo's own view angle, fitted so the photo sits centred and whole inside the 3D view.
function photoFov() {
  const c = currentScene.twin.camera, [W, H] = c.image_wh, a = view.clientWidth / view.clientHeight;
  const t = a >= W / H ? H / 2 / c.f_px : W / 2 / c.f_px / a;
  return THREE.MathUtils.radToDeg(2 * Math.atan(t));
}
const canMatch = (sd) => { const c = sd.twin?.camera; return !!(c?.position && c.R_cam_to_room && c.f_px > 0 && c.image_wh?.length === 2); };
function matchPhoto() {
  const c = currentScene.twin.camera, R = c.R_cam_to_room;
  matched = true;
  camera.position.set(...c.position);
  camera.quaternion.setFromRotationMatrix(new THREE.Matrix4().set(...R[0], 0, ...R[1], 0, ...R[2], 0, 0, 0, 0, 1));
  camera.fov = photoFov(); camera.updateProjectionMatrix();
  $('match').setAttribute('aria-pressed', 'true'); $('match').textContent = 'Leave the photo position';
  $('fadeBox').hidden = $('ghost').hidden = !assets.photo;
  dirty = true;
}

function applyColors() {
  live.items.forEach((it, i) => {
    const r = state.colors ? results?.[i] : null;
    for (const s of it.mats) {
      s.m.color.setHex(r ? VERDICT[r.verdict].color : s.base);
      if (s.map || s.vc) { s.m.map = r ? null : s.map; s.m.vertexColors = r ? false : s.vc; s.m.needsUpdate = true; }
    }
  });
  dirty = true;
}

// ---------- Panels ----------
const fmtMass = (m) => m < 1 ? (m * 1000).toFixed(0) + ' g' : m.toFixed(1) + ' kg';
const esc = (s) => String(s).replace(/[&<>"']/g, (ch) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[ch]));
const plural = (n, one, many = one + 's') => `${n} ${n === 1 ? one : many}`;
const ORDER = ['fall', 'tip', 'roll', 'heavy', 'unreach', 'safe'];
const DID = { resting: '', moving: '', slid: 'Slid', rolled: 'Rolled', toppled: 'Toppled', floated: 'Floated up', fell: 'Fell' };
const swatch = (v) => `<i style="background:#${VERDICT[v].color.toString(16).padStart(6, '0')}"></i>`;

function renderTable() {
  const order = live.items.map((_, i) => i);
  if (results) order.sort((a, b) => ORDER.indexOf(results[a].verdict) - ORDER.indexOf(results[b].verdict));
  if (!TESTS) return renderSizes();
  $('objTable').innerHTML = `<tr><th scope="col">Object</th><th scope="col">${results ? 'If pushed' : 'Now'}</th><th scope="col" class="num">Weight (guess)</th></tr>`;
  for (const i of order) {
    const it = live.items[i], r = results?.[i], tr = document.createElement('tr');
    tr.className = 'obj' + (i === selected ? ' sel' : '');
    tr.innerHTML = `<td><button>${esc(it.o.label)}</button></td><td class="v">${r ? swatch(r.verdict) + VERDICT[r.verdict].name : DID[it.worst] || 'In place'}</td><td class="num">${fmtMass(it.mass)}</td>`;
    if (!r) it.cell = tr.children[1];
    tr.addEventListener('click', () => selectObject(i));
    $('objTable').append(tr);
  }
  $('key').hidden = $('colors').hidden = !results;
  if (results) $('key').innerHTML = [...ORDER].reverse().map((v) => `<span title="${VERDICT[v].help}">${swatch(v)}${VERDICT[v].name} <b>${results.filter((r) => r.verdict === v).length}</b></span>`).join('');
  tally();
}
// Without the tests, the list shows what was found in the photo and how big it is.
function sizeText(o) {
  const cm = (v) => Math.max(1, Math.round(v * 100)), [a, b, c] = o.size;
  return o.shape === 'sphere' ? `${cm(a)}` : o.shape === 'cylinder' ? `${cm(a)} × ${cm(b)}` : `${cm(a)} × ${cm(b)} × ${cm(c)}`;
}
function renderSizes() {
  const all = [...currentScene.objects.map((o, i) => [o, i]), ...currentScene.furniture.map((o) => [o, -1])];
  $('objTable').innerHTML = '<tr><th scope="col">Object</th><th scope="col" class="num">Size in cm</th></tr>' +
    all.map(([o, i]) => `<tr${i >= 0 && i === selected ? ' class="sel"' : ''}><td>${esc(o.label)}</td><td class="num">${sizeText(o)}</td></tr>`).join('');
  $('tally').textContent = all.length ? `${plural(all.length, 'thing')} found. Sizes are estimates: width × height × depth.` : 'No objects were found in this photo.';
}
function tally() {
  if (!TESTS) return;
  const c = (s) => live.items.filter((i) => i.worst === s).length, n = live.items.length;
  const parts = [[c('fell'), 'fell'], [c('toppled'), 'toppled'], [c('floated'), 'floated up'], [c('slid') + c('rolled'), 'slid or rolled']].filter(([k]) => k).map(([k, w]) => `${k} ${w}`);
  $('tally').textContent = !n ? 'This room has no movable objects.' : parts.length ? `On screen: ${parts.join(', ')}, out of ${n}.` : `${plural(n, 'object')}, all in place.`;
}

const SAYS = { fell: 'Falls', 'knocked other off': 'Knocks something off', tipped: 'Tips over', 'tipped other': 'Tips something else', 'rolled away': 'Rolls away', 'slid away': 'Slides away',
               stall: 'Too heavy', jammed: 'Jams', slid: 'Slides', rolled: 'Rolls', held: 'Stays put', blocked: 'Blocked', missed: 'Not touched', 'hit other first': 'Another object in the way' };
function selectObject(i, scroll = true) {
  selected = i;
  renderTable();
  if (!TESTS) { $('objTable').querySelector('.sel')?.scrollIntoView({ block: 'nearest' }); return; }
  const r = results?.[i], it = live.items[i], el = $('detail');
  if (!r) {
    el.innerHTML = `<h2>${esc(it.o.label)}</h2><p class="note">${fmtMass(it.mass)}, ${it.o.support ? 'on ' + esc(it.o.support) : 'support not listed'}. Click it in the 3D view to push it, or test it from every side.</p><div class="btns"><button class="btn" id="goTest">Go to the robot test</button></div>`;
    $('goTest').onclick = () => { showTab('robot'); $('run').focus(); };
  } else {
    el.innerHTML = `<h2>${esc(r.label)}</h2><p class="v">${swatch(r.verdict)}${VERDICT[r.verdict].name}</p><p class="note">${esc(r.reasons.join('; '))}.${r.safest_direction ? ` Safest side to push: <b>${r.safest_direction}</b>.` : ''}</p>` +
      `<div class="btns"><button class="btn main" id="worst">Watch the worst push</button>${r.safest_direction ? '<button class="btn" id="safest">Watch the safest</button>' : ''}</div>` +
      '<table style="margin-top:10px"><tr><th scope="col">Pushed from</th><th scope="col">Result</th><th scope="col" class="num">Moved</th><th scope="col" class="num">Force</th></tr>' +
      r.directions.map((d) => `<tr><td>${d.from}</td><td>${SAYS[d.outcome]}${d.blocked_by ? `: ${d.blocked_by}` : ''}${d.knocked.length ? ` (${esc(d.knocked.map((x) => x.label + ' ' + x.what).join(', '))})` : ''}</td>` +
        (d.outcome === 'blocked' ? '<td></td><td></td>' : `<td class="num">${(d.slide_m * 100).toFixed(0)} cm</td><td class="num">${d.push_force_N.toFixed(0)} N</td>`) + '</tr>').join('') + '</table>';
    $('worst').onclick = () => replay(i, r.worst_direction);
    if (r.safest_direction) $('safest').onclick = () => replay(i, r.safest_direction);
  }
  if (scroll) el.scrollIntoView({ block: 'nearest' });
}

// Repeat one tested push in the room on screen, with the settings the test used.
function replay(i, dirName) {
  const c = lastRun.cfg, n = c.nDirs, k = [...Array(n).keys()].find((kk) => direction(kk, n).name === dirName);
  if (k == null) return;
  state.tilt = 0; state.g = lastRun.g; $('tilt').value = 0; $('g').value = state.g; labels();
  setPaused(false); leaveMatch(); resetRoom();
  for (let s = 0; s < Math.round(TH.settleSec / DT); s++) stepSim(live, 0);
  const it = live.items[i], P = planPush(live, i, k, n, c);
  if (P.blocked) { say(`${it.o.label} can't be reached from the ${dirName}: ${P.why}`); return; }
  startPush(live, P);
  Object.assign(live, { replayLeft: (results[i].directions[k].pushes ?? 1) - 1, replayIdx: i, replayK: k, replayN: n, replayCfg: c });
  // Move in close, from the current side, so the fingertip is easy to see.
  const p = new THREE.Vector3().copy(it.body.translation()), off = camera.position.clone().sub(p);
  controls.target.copy(p);
  camera.position.copy(p).add(off.setLength(Math.min(off.length(), Math.max(1.8, it.h * 4))));
  controls.update();
  say(`Robot pushes ${it.o.label} from the ${dirName}`);
}

function say(text) {
  const li = document.createElement('li');
  li.textContent = `${live.time.toFixed(1)} s: ${text}`;
  $('log').prepend(li); $('logEmpty').hidden = true;
  if ($('log').children.length > 80) $('log').lastChild.remove();
  $('hint').textContent = text;
}

const TABS = { room: 't-room', grav: 't-grav', robot: 't-robot' };
function showTab(name) {
  for (const [k, id] of Object.entries(TABS)) { const on = k === name; $(id).setAttribute('aria-selected', on); $(id).tabIndex = on ? 0 : -1; $('p-' + k).hidden = !on; }
}
Object.entries(TABS).forEach(([k, id], i, all) => {
  $(id).addEventListener('click', () => showTab(k));
  $(id).addEventListener('keydown', (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key]; if (!step) return;
    const [nk, nid] = all[(i + step + all.length) % all.length]; showTab(nk); $(nid).focus();
  });
});

function clearResults() {
  if (running) running.stop = true;
  results = null; lastRun = null; selected = -1;
  $('detail').innerHTML = ''; $('exports').hidden = $('stale').hidden = true;
}
function showRoom(sd, sceneAssets) {
  clearResults();
  leaveMatch();
  if (assets !== sceneAssets) for (const m of assets.meshes.values()) m.traverse((n) => { if (n.isMesh) n.geometry.dispose(); });
  currentScene = sd; assets = sceneAssets;
  state.tilt = 0; state.g = 9.81; $('tilt').value = 0; $('g').value = 9.81; labels();
  buildWorld();
  settleInfo = settleCheck(sd);
  renderTable();
  const R = sd.room, nMesh = live.meshCount;
  $('roomName').textContent = sd.name || 'Unnamed room';
  $('physBox').hidden = !nMesh;
  $('facts').innerHTML = [['Floor', `${R.width.toFixed(1)} × ${R.depth.toFixed(1)} m`], ['Height', `${R.height.toFixed(1)} m`], ['Can move', plural(sd.objects.length, 'object')], ['Fixed', plural(sd.furniture.length, 'piece') + ' of furniture'],
    ...(nMesh ? [['3D meshes', `${nMesh} of ${sd.objects.length + sd.furniture.length}`]] : [])].map(([a, b]) => `<dt>${a}</dt><dd>${b}</dd>`).join('');
  const m = settleInfo.moved;
  $('settle').className = 'check' + (m.length ? ' warn' : '');
  $('settle').textContent = m.length ? `${m.map((x) => x.label).join(', ')} moved without being touched. The rebuilt size or position is probably off, so don't rely on ${m.length === 1 ? 'its' : 'their'} results.`
    : 'Stable: every object stays still when nothing touches it.';
  const warn = [...(sd.twin?.room_extent?.warnings || []), ...(sd.twin?.notes || [])].filter((x) => typeof x === 'string');
  $('roomNotes').innerHTML = warn.length ? `<details><summary>Notes from the 3D rebuild (${warn.length})</summary><ul class="note">${warn.map((w) => `<li>${esc(w)}</li>`).join('')}</ul></details>` : '';
  $('photoBox').hidden = !(assets.photo || canMatch(sd));
  $('match').hidden = !canMatch(sd);
  $('photo').hidden = !assets.photo;
  if (assets.photo) { $('photo').src = $('ghost').src = assets.photo; }
  $('hint').textContent = TESTS ? 'Click an object to push it. Drag to look around.' : 'Drag to look around. Click an object to see its size.';
  $('runInfo').textContent = 'Usually takes 2 to 30 seconds. The room on screen stays still while it runs.';
  wholeRoom();
}
$('photo').addEventListener('error', () => { assets.photo = null; $('photo').hidden = $('ghost').hidden = $('fadeBox').hidden = true; });

// ---------- Opening files ----------
// Check a room file and fill in what is missing, so a bad file gives a clear message instead of a broken room.
function readScene(raw) {
  if (raw && Array.isArray(raw.actors)) throw new Error('This is a street scene from Phase 0. The simulator opens rooms: choose the room zip or room_scene.json.');
  if (raw?.format === 'safety_map/v1') throw new Error('This is a saved test result, not a room. Open the room_scene.json it was made from.');
  if (!raw || !Array.isArray(raw.objects)) throw new Error('This is not a room file. Choose the whole room zip, without unzipping it, or the file named room_scene.json.');
  const num = (x) => typeof x === 'number' && Number.isFinite(x);
  const vec = (v, n) => Array.isArray(v) && v.length >= n && v.slice(0, n).every(num);
  const DIMS = { sphere: 1, cylinder: 2 };   // sphere: diameter; cylinder: diameter, height; box: width, height, depth
  const item = (o, i, what) => {
    const label = o?.label != null ? String(o.label) : `${what} ${i + 1}`;
    if (!vec(o?.position, 3)) throw new Error(`"${label}" has no valid position (three numbers, in metres).`);
    const dims = DIMS[o.shape] ?? 3;
    if (!vec(o.size, dims) || o.size.slice(0, dims).some((s) => s <= 0)) throw new Error(`"${label}" has no valid size (${dims} number${dims > 1 ? 's' : ''} above zero, in metres).`);
    for (const k of ['mass', 'friction', 'restitution', 'yaw']) if (o[k] != null && !num(o[k])) throw new Error(`"${label}" has a ${k} that is not a number.`);
    if (o.mass != null && o.mass <= 0) throw new Error(`"${label}" has a mass of zero or less.`);
    return { ...o, label };
  };
  const objects = raw.objects.map((o, i) => item(o, i, 'object')), furniture = (raw.furniture || []).map((o, i) => item(o, i, 'furniture'));
  const reach = (a) => 2 * Math.max(1.5, ...[...objects, ...furniture].map((o) => Math.abs(o.position[a]) + (o.size[a] ?? o.size[0]) / 2 + 0.3));
  const r = raw.room || {}, ok = (x) => num(x) && x > 0;
  const room = { ...r, width: ok(r.width) ? r.width : reach(0), depth: ok(r.depth) ? r.depth : reach(2), height: ok(r.height) ? r.height : 2.6 };
  return { ...raw, room, objects, furniture };
}
// Do these SAM 3D shapes belong to this room? Same object in the same place; "chair 1" alone is in many rooms.
const shapesFit = (placements, sd) => [...sd.objects, ...sd.furniture].some((o) => {
  const at = placements.get(slug(o.label))?.of;
  return at && at.every((v, i) => Math.abs(v - o.position[i]) < 0.02);
});
const baseName = (n) => n.split(/[\\/]/).pop();
const IMG = /\.(jpe?g|png|webp)$/i;
async function openFiles(fileList, name = null) {
  $('openError').hidden = true;
  $('choose').disabled = true;
  let title = '';
  try {
    const got = [];   // { name, data: Uint8Array }
    for (const f of fileList) {
      const data = new Uint8Array(await f.arrayBuffer());
      if (/\.zip$/i.test(f.name)) {
        let inside;
        try { inside = unzipSync(data, { filter: (e) => /(\.json|\.glb|(^|\/)image\.(png|jpe?g))$/i.test(e.name) && e.originalSize < 2e8 }); }
        catch { throw new Error(`${f.name} could not be unzipped. The file may be damaged or not fully downloaded.`); }
        for (const [name, d] of Object.entries(inside)) got.push({ name, data: d, from: f.name });
      } else got.push({ name: f.name, data });
    }
    let placements = null;   // SAM 3D scene_meshes.json, if any
    for (const f of got.filter((f) => /\.json$/i.test(f.name))) {
      try { const j = JSON.parse(new TextDecoder().decode(f.data)), idx = readMeshIndex(j); if (Array.isArray(j?.results) && !j.objects) f.meshIndex = true; if (idx) { placements = new Map([...(placements ?? []), ...idx]); f.meshIndex = true; } } catch { /* not a mesh index */ }
    }
    const jsons = got.filter((f) => /\.json$/i.test(f.name) && !f.meshIndex).sort((a, b) => (baseName(b.name) === 'room_scene.json') - (baseName(a.name) === 'room_scene.json') || a.name.length - b.name.length);
    const glbs = got.filter((f) => /\.glb$/i.test(f.name)), img = got.find((f) => IMG.test(f.name));
    let sd, sceneAssets;
    if (jsons.length) {
      let firstErr;
      for (const j of jsons) {
        let raw;
        try { raw = JSON.parse(new TextDecoder().decode(j.data)); } catch { firstErr ??= new Error(`${baseName(j.name)} is not valid JSON.`); continue; }
        try { sd = readScene(raw); title = j.from ?? j.name; break; } catch (err) { firstErr ??= err; }
      }
      if (!sd) throw firstErr;
      sceneAssets = { meshes: new Map(), photo: null, placements: null };
    } else if (glbs.length || img || placements) {   // extra files for the room that is already open
      if (placements && !shapesFit(placements, currentScene)) throw new Error('This file has only the 3D shapes, not the room they belong to. Choose the complete room zip, or choose the room zip and this file together.');
      sd = currentScene; title = $('sceneSel').selectedOptions[0].textContent;
      sceneAssets = { meshes: new Map(assets.meshes), photo: assets.photo, placements: assets.placements };
    } else throw new Error(fileList.length ? 'No room file found. Choose the room zip or room_scene.json.' : 'No file was dropped.');
    if (placements) sceneAssets.placements = new Map([...(sceneAssets.placements ?? []), ...placements]);
    if (img) sceneAssets.photo = URL.createObjectURL(new Blob([img.data]));
    for (const g of glbs) {
      try {
        const { scene: root } = await new GLTFLoader().parseAsync(g.data.buffer.slice(g.data.byteOffset, g.data.byteOffset + g.data.byteLength), '');
        root.updateMatrixWorld(true);
        root.traverse((n) => { n.userData.shared = true; });
        sceneAssets.meshes.set(fileSlug(g.name), root);
      } catch { throw new Error(`${baseName(g.name)} could not be read as a .glb mesh.`); }
    }
    addRoom(jsons.length ? name ?? `Your file: ${baseName(title)}` : title, sd, sceneAssets, !jsons.length);
    if (glbs.length && !live.meshCount) say(`No object matches ${glbs.map((g) => baseName(g.name)).join(', ')}. Name each mesh after its object, for example ${slug(sd.objects[0]?.label ?? 'chair 1')}.glb.`);
    $('dlg').close();
    return true;
  } catch (err) {
    $('openError').textContent = err.message; $('openError').hidden = false;
    if (!$('dlg').open) $('dlg').showModal();
    $('openError').scrollIntoView({ block: 'nearest' });
  } finally {   // also after a room opened, so that another one can be chosen
    $('choose').disabled = false; $('file').value = '';
  }
}
function addRoom(title, sd, sceneAssets, replace) {
  if (replace) { const r = ROOMS[$('sceneSel').value]; r.assets = sceneAssets; assets = r.assets; }
  else { ROOMS.push({ title, scene: sd, assets: sceneAssets }); $('sceneSel').add(new Option(title, ROOMS.length - 1)); $('sceneSel').value = ROOMS.length - 1; }
  showRoom(sd, sceneAssets);
}
$('open').addEventListener('click', () => { $('openError').hidden = true; $('dlg').showModal(); });
$('closeDlg').addEventListener('click', () => $('dlg').close());
$('choose').addEventListener('click', () => $('file').click());
$('file').addEventListener('change', (e) => openFiles([...e.target.files]));
let dragDepth = 0;
const hasFiles = (e) => [...(e.dataTransfer?.types || [])].includes('Files');
addEventListener('dragenter', (e) => { if (hasFiles(e)) { dragDepth++; $('dropzone').hidden = false; } });
addEventListener('dragleave', (e) => { if (hasFiles(e) && --dragDepth <= 0) { dragDepth = 0; $('dropzone').hidden = true; } });
addEventListener('dragover', (e) => e.preventDefault());
addEventListener('drop', (e) => { e.preventDefault(); dragDepth = 0; $('dropzone').hidden = true; const files = [...e.dataTransfer.files];
  if (helper && files.length === 1 && !/\.(zip|json|glb)$/i.test(files[0].name)) { showAdd(); pickPhoto(files[0]); }
  else if (files.length) openFiles(files); });
$('sceneSel').addEventListener('change', (e) => {
  const v = e.target.value;
  if (v.startsWith('saved:')) { openSaved(v.slice(6)); return; }
  const r = ROOMS[v]; showRoom(r.scene, r.assets);
});

// ---------- Photo to 3D, through the helper on this computer ----------
// "Start simulator.bat" starts the helper, and Vite passes /api on to it (vite.config.js).
let helper = null, photo = null, watching = null, polling = false;
const STEPS_GPU = [['measuring', 'Measuring the room and finding objects'], ['shaping', 'Making the real 3D shapes'], ['packing', 'Putting the room together']];
const STEPS_KAGGLE = [['uploading', 'Sending the photo to Kaggle'], ['starting', 'Starting the notebook'], ['queued', 'Waiting for a Kaggle GPU'], ['running', 'Building the 3D room'], ['downloading', 'Getting the room back']];
const stepsOf = (job) => job.mode !== 'gpu' ? STEPS_KAGGLE : STEPS_GPU.filter(([k]) => k !== 'shaping' || job.shapes);
const isActive = (job) => !!job && stepsOf(job).some(([k]) => k === job.stage);
const roomTitle = (id) => {
  const [, y, mo, d, h, mi] = id.match(/(\d{4})(\d\d)(\d\d)_(\d\d)(\d\d)/);
  return `Your room, ${new Date(y, mo - 1, d, h, mi).toLocaleString([], { day: 'numeric', month: 'short', hour: 'numeric', minute: '2-digit' })}`;
};
async function api(path, options) {
  let r, body;
  try { r = await fetch(path, options); body = await r.json(); }
  catch { throw new Error('The simulator window on your PC is closed. Double-click Start simulator.bat again.'); }
  if (!r.ok) throw new Error(body.error || 'Something went wrong.');
  return body;
}
function addSaved(id) {
  if ([...$('sceneSel').options].some((o) => o.value === `saved:${id}` || o.dataset.saved === id)) return;
  $('sceneSel').add(new Option(roomTitle(id), `saved:${id}`));
  sortSaved();
}
function sortSaved() {   // the rooms made from photos, newest first, also after one was opened
  const sel = $('sceneSel'), chosen = sel.value, idOf = (o) => o.dataset.saved ?? o.value.match(/^saved:(.+)/)?.[1];
  [...sel.options].filter(idOf).sort((a, b) => idOf(b).localeCompare(idOf(a))).forEach((o) => sel.add(o));
  sel.value = chosen;
}
async function openSaved(id) {
  try {
    const r = await fetch(`api/rooms/${id}.zip`);
    if (!r.ok) throw new Error();
    if (!await openFiles([new File([await r.blob()], 'room.zip')], roomTitle(id))) return;
    [...$('sceneSel').options].find((o) => o.value === `saved:${id}`)?.remove();
    $('sceneSel').selectedOptions[0].dataset.saved = id;
    sortSaved();
  } catch {
    $('sceneSel').value = String(ROOMS.findIndex((x) => x.scene === currentScene));
    $('hint').textContent = 'That room could not be opened. Check that the simulator window on your PC is still open.';
  }
}
function showJob(job) {
  $('job').hidden = !job;
  if (!job) return;
  const active = isActive(job), gpu = job.mode === 'gpu', steps = stepsOf(job), at = steps.findIndex(([k]) => k === job.stage), basic = !gpu && job.stage === 'done' && /^mask2former/.test(job.segmentation);
  $('job').dataset.stage = job.stage;
  $('jobTitle').textContent = active ? `Making your 3D room (${Math.floor(job.elapsed / 60)} min so far)` : job.stage === 'done' ? 'Your 3D room is ready' : 'The photo could not be turned into 3D';
  $('jobSteps').hidden = !active;
  $('jobSteps').innerHTML = steps.map(([, t], i) => `<li class="${i < at ? 'done' : i === at ? 'now' : ''}">${t}</li>`).join('');
  $('jobText').textContent = job.error || (gpu && active ? `${job.note ? job.note + '. ' : ''}${job.shapes ? 'Allow about a minute for each object.' : 'This takes about a minute.'} Keep the simulator window open and the PC on.` : job.note) || (active ? 'This usually takes 15 to 25 minutes. You can close this tab, but keep the simulator window on your PC open.'
    : basic ? 'Made with the basic object finder, because this Kaggle notebook has no HF_TOKEN. To use SAM 3, open the notebook on Kaggle, choose Edit, then Add-ons, Secrets, and tick HF_TOKEN.' : '');
  $('jobText').hidden = !$('jobText').textContent;
  $('jobLink').hidden = !(job.version && (job.stage !== 'done' || basic)); $('jobLink').href = job.url;
  $('add').disabled = active;
}
async function poll() {
  if (polling) return;
  polling = true;
  try {
    helper = await api('api/status');
    const job = helper.job;
    helper.rooms.forEach(addSaved);
    showJob(job);
    if (isActive(job)) watching = job.id;
    else if (watching && watching === job?.id) { watching = null; if (job.stage === 'done') await openSaved(job.id); }
  } catch (err) {
    if (watching) { $('jobText').textContent = err.message; $('jobText').hidden = false; }
  }
  polling = false;
  if (watching) setTimeout(poll, 5000);
}
function pickPhoto(file) {
  $('addError').hidden = true;
  if ($('preview').src) URL.revokeObjectURL($('preview').src);
  photo = file; $('preview').src = URL.createObjectURL(file);
  $('preview').hidden = $('make').hidden = false; $('choosePhoto').textContent = 'Choose another photo';
}
$('preview').addEventListener('error', () => {
  photo = null; $('preview').hidden = $('make').hidden = true;
  $('addError').textContent = 'This file could not be shown as a photo. iPhone HEIC photos have to be saved as JPG first.'; $('addError').hidden = false;
});
function showAdd() {
  const on = !!helper && !helper.problem;
  $('addReady').hidden = !on; $('addOff').hidden = !!helper; $('make').hidden = !on || !photo;
  $('addError').hidden = !helper?.problem; $('addError').textContent = helper?.problem || '';
  const gpu = helper?.mode === 'gpu';
  $('addHow').textContent = !gpu ? 'Your photo goes to a private notebook on your own Kaggle account. The 3D room opens here when it is ready, usually after 15 to 25 minutes.'
    : `Your photo stays on this PC, and your own graphics card makes the 3D room. It opens here when it is ready, usually after ${helper.shapes ? '5 to 15 minutes. Each object takes about a minute' : 'about a minute'}.`;
  $('deskBox').hidden = !helper?.desk;
  $('hours').textContent = helper?.gpu_hours == null ? '' : `When the simulator started, you had ${helper.gpu_hours} free Kaggle GPU hours left this week.`;
  if (!$('addDlg').open) $('addDlg').showModal();
}
$('add').addEventListener('click', async () => { if (!helper) await poll(); showAdd(); });   // the helper may have been started after the page
$('closeAdd').addEventListener('click', () => $('addDlg').close());
$('choosePhoto').addEventListener('click', () => $('photoFile').click());
$('photoFile').addEventListener('change', (e) => { if (e.target.files[0]) pickPhoto(e.target.files[0]); e.target.value = ''; });
$('make').addEventListener('click', async () => {
  $('make').disabled = true; $('addError').hidden = true;
  try {
    const { job } = await api('api/photo', { method: 'POST', headers: { 'X-Room-Helper': '1', ...($('desk').checked && helper?.desk ? { 'X-Desk': '1' } : {}) }, body: photo });
    watching = job.id; showJob(job); $('addDlg').close(); setTimeout(poll, 1500);
  } catch (err) { $('addError').textContent = err.message; $('addError').hidden = false; }
  $('make').disabled = false;
});

// ---------- Controls ----------
const SHAKE_PEAK = (2 * Math.PI * SHAKE_HZ) ** 2 / 9.81;
function labels() {
  $('gVal').textContent = `${state.g.toFixed(2)} m/s²`;
  $('tiltVal').textContent = state.tilt ? `${Math.abs(state.tilt)}° to the ${state.tilt > 0 ? 'right' : 'left'}` : 'level';
  $('shVal').textContent = `${(state.shakeAmp * 100).toFixed(1)} cm (${(state.shakeAmp * SHAKE_PEAK).toFixed(1)} g)`;
  $('spVal').textContent = `${cfg.speed.toFixed(2)} m/s`; $('dpVal').textContent = `${(cfg.depth * 100).toFixed(0)} cm`;
  $('flVal').textContent = `${cfg.forceLimit} N`; $('phVal').textContent = `${Math.round(cfg.heightFrac * 100)}%`;
  $('fadeVal').textContent = `${$('fade').value}%`; $('ghost').style.opacity = $('fade').value / 100;
  if (lastRun) $('stale').hidden = JSON.stringify(lastRun.cfg) === JSON.stringify(cfg) && lastRun.g === state.g;
}
const onInput = (id, fn) => $(id).addEventListener('input', (e) => { fn(+e.target.value); labels(); });
const newGravity = () => { live.world.gravity = gravityVec(state.g, state.tilt); wake(); };
const wake = () => { for (const it of live.items) it.body.wakeUp(); };
onInput('g', (v) => { state.g = v; newGravity(); });
onInput('tilt', (v) => { state.tilt = v; newGravity(); });
onInput('sh', (v) => { state.shakeAmp = v / 100; });
onInput('sp', (v) => { cfg.speed = v; }); onInput('dp', (v) => { cfg.depth = v / 100; });
onInput('fl', (v) => { cfg.forceLimit = v; }); onInput('ph', (v) => { cfg.heightFrac = v / 100; });
onInput('nd', (v) => { cfg.nDirs = v; }); onInput('rp', (v) => { cfg.repeats = v; }); onInput('fade', () => {});
document.querySelectorAll('[data-g]').forEach((b) => b.addEventListener('click', () => { $('g').value = b.dataset.g; $('g').dispatchEvent(new Event('input')); }));
const press = (id, on) => $(id).setAttribute('aria-pressed', on);
function setPaused(on) { state.paused = on; $('pause').textContent = on ? 'Play' : 'Pause'; press('pause', on); }
function setQuake(on) { state.quake = on; $('quake').textContent = on ? 'Stop shaking' : 'Keep shaking'; press('quake', on); }
$('shake').addEventListener('click', () => { setPaused(false); state.shakeUntil = live.time + 3; say('Shaking for 3 seconds'); });
$('quake').addEventListener('click', () => { setPaused(false); setQuake(!state.quake); });
$('pause').addEventListener('click', () => setPaused(!state.paused));
$('slow').addEventListener('click', () => { state.slow = !state.slow; press('slow', state.slow); });
$('reset').addEventListener('click', () => { state.tilt = 0; $('tilt').value = 0; labels(); resetRoom(); $('hint').textContent = 'Everything is back in place.'; });
$('home').addEventListener('click', wholeRoom);
$('colors').addEventListener('click', () => { state.colors = !state.colors; press('colors', state.colors); applyColors(); });
$('phys').addEventListener('click', () => {
  state.phys = !state.phys;
  $('phys').setAttribute('aria-pressed', String(state.phys));
  $('phys').textContent = state.phys ? 'Hide physics shapes' : 'Show physics shapes';
  live?.group.traverse((n) => { if (n.userData.phys) n.visible = state.phys; });
  dirty = true;
});
$('match').addEventListener('click', () => { if (matched) { leaveMatch(); controls.update(); } else matchPhoto(); });
$('low').addEventListener('change', (e) => { lowAuto = false; setQuality(e.target.checked); try { localStorage.setItem('roomtwin.low', e.target.checked ? '1' : '0'); } catch { /* storage blocked */ } });
$('shot').addEventListener('click', () => { renderer.render(scene, camera); renderer.domElement.toBlob((b) => b && save('room_twin.png', b)); });

$('run').addEventListener('click', async () => {
  if (!live.items.length) { $('runInfo').textContent = 'This room has no movable objects to test.'; return; }
  const job = running = { stop: false }, c = { ...cfg }, g = state.g, sd = currentScene, bar = $('progress');
  $('run').disabled = true; $('cancel').hidden = bar.hidden = false; bar.value = 0;
  $('runInfo').textContent = 'Testing. The room on screen stays still while it runs.';
  await new Promise((r) => setTimeout(r, 20));
  const r = await runAll(sd, c, job, (f) => { bar.value = f; });
  running = null;
  $('run').disabled = false; $('cancel').hidden = bar.hidden = true;
  if (!r || job.stop) { if (sd === currentScene) $('runInfo').textContent = 'Stopped. No new results were saved.'; return; }
  results = r.results; lastRun = { cfg: c, g, seconds: r.seconds, at: new Date().toISOString() };
  const pushes = results.reduce((a, x) => a + x.directions.reduce((b, d) => b + (d.pushes || 0), 0), 0);
  $('runInfo').textContent = `Done: ${pushes} pushes in ${r.seconds.toFixed(1)} seconds. Choose an object in the list to see each side and watch the push.`;
  $('exports').hidden = false; $('detail').innerHTML = ''; selected = -1; $('hint').textContent = 'Colours show the worst result for each object.';
  state.colors = true; press('colors', true);
  resetRoom(); labels();
});
$('cancel').addEventListener('click', () => { if (running) running.stop = true; });

function save(name, data, type) {
  const a = document.createElement('a');
  a.href = URL.createObjectURL(data instanceof Blob ? data : new Blob([data], { type }));
  a.download = name; a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 2000);
}
function safetyMap() {
  if (!results) return null;
  const sum = { safe: 0, tip: 0, fall: 0, roll: 0, heavy: 0, unreach: 0 };
  for (const r of results) sum[r.verdict]++;
  return {
    format: 'safety_map/v1',
    scene: currentScene.name ?? null,
    created: lastRun.at,
    engine: 'Rapier 0.21 (rapier3d-compat) in the browser, 120 Hz',
    gravity_mps2: lastRun.g,
    pusher: { tool: 'kinematic ball fingertip (radius 6-20 mm, scaled to object height) on a horizontal arm that needs 35 cm of free space', speed_mps: lastRun.cfg.speed, push_depth_m: lastRun.cfg.depth,
              force_limit_N: lastRun.cfg.forceLimit, push_height_frac: lastRun.cfg.heightFrac, directions: lastRun.cfg.nDirs,
              pushes_per_side: lastRun.cfg.repeats, approach_gap_m: TH.approachGap, hold_s: TH.holdSec, observe_after_s: TH.afterSec,
              direction_frame: 'front = +z (camera side), right = +x, back = -z (back wall)' },
    thresholds: { fall_if_drop_m: TH.fallDrop, tip_if_tilt_deg: TH.tipDeg, too_heavy_if_median_push_force_over_N: lastRun.cfg.forceLimit,
                  robot_stops_if_force_over_N_for_3_steps: lastRun.cfg.forceLimit, too_heavy_vs_jammed: 'too heavy if friction x mass x g >= 0.5 x force limit',
                  rolls_away_if_moved_more_than: `push depth x pushes + ${TH.rollAway} m`, or_ball_still_rolling_after_s: TH.afterSec + 4 },
    settle_check: settleInfo,
    summary: sum,
    legend: Object.fromEntries(Object.entries(VERDICT).map(([k, v]) => [k, { name: v.name, color: '#' + v.color.toString(16).padStart(6, '0') }])),
    objects: results.map((r) => ({ ...r, verdict_name: VERDICT[r.verdict].name })),
    run_seconds: +lastRun.seconds.toFixed(2),
  };
}
function reportMd() {
  const m = safetyMap(); if (!m) return null;
  const L = [];
  L.push(`# Robot push safety report`, '', `Scene: **${m.scene ?? 'unnamed'}**  `, `Created: ${m.created} with ${m.engine}`, '');
  L.push(`## Summary`, '', `| Safe | May tip | May fall | Rolls away | Too heavy | Blocked |`, `|---|---|---|---|---|---|`,
         `| ${m.summary.safe} | ${m.summary.tip} | ${m.summary.fall} | ${m.summary.roll} | ${m.summary.heavy} | ${m.summary.unreach} |`, '');
  const s = m.settle_check;
  L.push(`**Stability check:** ${s.at_rest}/${s.objects} objects stay at rest for ${s.seconds} s with no push` + (s.moved.length ? ` (moved on their own: ${s.moved.map((x) => x.label).join(', ')}).` : '.'), '');
  L.push(`## Virtual pusher`, '',
    `- Tool: ${m.pusher.tool}`,
    `- ${m.pusher.directions} directions per object, ${m.pusher.pushes_per_side} push(es) in a row per side, ${m.pusher.speed_mps} m/s, ${m.pusher.push_depth_m * 100} cm past first touch, at ${Math.round(m.pusher.push_height_frac * 100)}% of object height`,
    `- Force limit ${m.pusher.force_limit_N} N: the fingertip stops when the push force stays above it ("too heavy" if sliding the object alone needs at least half the limit, otherwise "jammed" against something)`,
    `- Gravity ${m.gravity_mps2} m/s². Rolls away = ends more than ${TH.rollAway * 100} cm further than the robot pushed it. Fell = dropped more than ${m.thresholds.fall_if_drop_m} m; tipped = ends tilted more than ${m.thresholds.tip_if_tilt_deg}°`,
    `- Directions: ${m.pusher.direction_frame}`, '');
  L.push(`## Objects`, '', `| Object | Mass | Verdict | Why | Safest side | Median push force |`, `|---|---|---|---|---|---|`);
  const order = ['fall', 'tip', 'roll', 'heavy', 'unreach', 'safe'];
  for (const r of [...m.objects].sort((a, b) => order.indexOf(a.verdict) - order.indexOf(b.verdict)))
    L.push(`| ${r.label} | ${fmtMass(r.mass_kg)} | ${r.verdict_name} | ${r.reasons.join('; ')} | ${r.safest_direction ?? '-'} | ${r.push_force_N_median} N |`);
  L.push('', `## Limits`, '',
    `- Shapes are simple boxes, cylinders and spheres from one photo; the hidden back of each object is guessed.`,
    `- Mass and friction come from a class table, not from the photo, so "too heavy" depends on those guesses.`,
    `- The fingertip is position-controlled with a force cut-off; a real robot's force control is smoother.`,
    `- Furniture is fixed in place. Only the fingertip touches things in the physics; the arm is only checked for free space (35 cm, straight back from the fingertip).`, '');
  return L.join('\n');
}
$('saveMap').addEventListener('click', () => save('safety_map.json', JSON.stringify(safetyMap(), null, 2), 'application/json'));
$('saveReport').addEventListener('click', () => save('safety_report.md', reportMd(), 'text/markdown'));

// ---------- Pointer: hover names an object, click pushes it once from the camera's side ----------
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2();
function pick(e) {
  const b = renderer.domElement.getBoundingClientRect();
  ndc.set(((e.clientX - b.left) / b.width) * 2 - 1, -((e.clientY - b.top) / b.height) * 2 + 1);
  ray.setFromCamera(ndc, camera);
  // Only what is drawn as a surface counts. The hidden physics outlines are lines, and three.js accepts a line up to
  // 1 m from the pointer, which picked the wrong object.
  let o = ray.intersectObjects(live.items.map((i) => i.mesh), true).find((h) => h.object.isMesh)?.object;
  while (o && !o.userData.item) o = o.parent;
  return o?.userData.item ?? null;
}
let downAt = null, hoverAt = null;
renderer.domElement.addEventListener('pointerdown', (e) => { downAt = [e.clientX, e.clientY]; $('tag').hidden = true; });
renderer.domElement.addEventListener('pointermove', (e) => {
  if (downAt && Math.hypot(e.clientX - downAt[0], e.clientY - downAt[1]) > 5) leaveMatch();
  if (!e.buttons && e.pointerType === 'mouse') hoverAt = e;
});
renderer.domElement.addEventListener('wheel', leaveMatch, { passive: true, capture: true });
renderer.domElement.addEventListener('pointerleave', () => { hoverAt = null; $('tag').hidden = true; });
renderer.domElement.addEventListener('pointercancel', () => { downAt = null; });
renderer.domElement.addEventListener('pointerup', (e) => {
  const d = downAt; downAt = null;
  if (!d || Math.hypot(e.clientX - d[0], e.clientY - d[1]) > 5) return;
  const it = pick(e);
  if (!it) return;
  const idx = live.items.indexOf(it);
  selectObject(idx, false);
  if (!TESTS) { $('hint').textContent = `${it.o.label}: ${sizeText(it.o)} cm`; return; }
  if (live.push && !live.push.done) { say('The robot is still pushing. Click again when it has finished.'); return; }
  const push = ray.ray.direction.clone(); push.y = 0;
  if (push.lengthSq() < 1e-6) return;
  push.normalize();
  const from = push.clone().negate();
  const P = planPushDir(live, idx, { name: 'your side', angle: THREE.MathUtils.radToDeg(Math.atan2(from.x, from.z)), from, push }, cfg);
  if (P.blocked) { say(`${it.o.label} can't be pushed from your side: ${P.why}. Turn the view and try again.`); return; }
  setPaused(false);
  live.replayLeft = 0;
  startPush(live, P);
  say(`Robot pushes ${it.o.label} from your side`);
});
function hover() {
  const e = hoverAt; if (!e) return;
  hoverAt = null;
  const it = pick(e), t = $('tag');
  renderer.domElement.style.cursor = it ? 'pointer' : '';
  t.hidden = !it;
  if (!it) return;
  const r = results?.[live.items.indexOf(it)], b = view.getBoundingClientRect();
  t.textContent = it.o.label + (r ? `: ${VERDICT[r.verdict].name.toLowerCase()}` : '');
  const x = e.clientX - b.left;
  t.style.left = `${Math.min(x + 14, b.width - t.offsetWidth - 6)}px`; t.style.top = `${Math.max(4, e.clientY - b.top - 34)}px`;
}

// ---------- What each object has done since the last reset ----------
const RANK = { resting: 0, moving: 0, slid: 1, rolled: 1, toppled: 2, floated: 2, fell: 3 };
const UP = new THREE.Vector3(0, 1, 0);
function classify(it) {
  const p = it.body.translation(), v = it.body.linvel();
  const drop = it.start.y - it.halfH - (p.y - vertExtent(it)), horiz = Math.hypot(p.x - it.start.x, p.z - it.start.z);
  if (drop > TH.fallDrop) return 'fell';
  if (p.y - it.start.y > 0.3) return 'floated';
  if (it.shape !== 'sphere' && angleDeg(upOf(it.body, _v), UP) > 40) return 'toppled';
  if (horiz > 0.08) return it.shape === 'sphere' ? 'rolled' : 'slid';
  return Math.hypot(v.x, v.y, v.z) > 0.05 ? 'moving' : 'resting';
}
function updateStatus() {
  let changed = false;
  for (const it of live.items) {
    const s = classify(it);
    if (RANK[s] <= RANK[it.worst]) continue;
    it.worst = s; changed = true;
    say(`${it.o.label} ${s}`);
    if (it.cell) it.cell.textContent = DID[s];
  }
  if (changed) tally();
}

// ---------- Main loop ----------
let acc = 0, last = performance.now(), statusTimer = 0, slowFrames = 0;
function frame(now) {
  requestAnimationFrame(frame);
  const gap = now - last, elapsed = Math.min(gap / 1000, 0.1); last = now;
  const shaking = state.quake || live.time < state.shakeUntil;
  const active = !state.paused && (shaking || live.wasShaking || live.replayLeft > 0 || (live.push && !live.push.done) || live.items.some((i) => !i.body.isSleeping()));
  if (active) {
    acc += elapsed * (state.slow ? 0.25 : 1);
    let n = 0;
    while (acc >= DT && n < 8) { stepSim(live, state.quake || live.time < state.shakeUntil ? state.shakeAmp : 0); acc -= DT; n++; }
    if (n === 8) acc = 0;
    if (live.replayLeft > 0 && live.push?.done && live.time - live.push.doneAt > 1.5) {   // the test's repeated pushes, 1.5 s apart
      live.replayLeft--;
      const P = planPush(live, live.replayIdx, live.replayK, live.replayN, live.replayCfg);
      if (P.blocked) live.replayLeft = 0; else startPush(live, P);
    }
    if (n) syncMeshes();
    if ((statusTimer += elapsed) > 0.1 && live.time > 0.3) { statusTimer = 0; updateStatus(); }
  } else acc = 0;
  hover();
  if (!matched) controls.update();
  if (!dirty) { slowFrames = 0; return; }
  dirty = false;
  renderer.render(scene, camera);
  // Under about 20 frames a second for 40 frames in a row: switch to low-power drawing (unless the user chose).
  if (lowAuto && !lowPower && !running && document.visibilityState === 'visible') { slowFrames = gap > 50 && gap < 1000 ? slowFrames + 1 : 0; if (slowFrames > 40) setQuality(true); }
}
function syncMeshes() {
  for (const p of live.roomParts) p.group.position.copy(p.body.translation());
  for (const it of live.items) { it.mesh.position.copy(it.body.translation()); it.mesh.quaternion.copy(it.body.rotation()); }
  const pm = live.probe.mesh, on = !!live.push && !live.push.done;
  if (on) { pm.position.copy(live.probe.body.translation()); pm.rotation.y = THREE.MathUtils.degToRad(live.push.dir.angle); }
  pm.visible = on;
  dirty = renderer.shadowMap.needsUpdate = true;
}

ROOMS.forEach((r, i) => { r.scene = readScene(r.scene); r.assets = { meshes: new Map(), photo: r.photo ?? null }; $('sceneSel').add(new Option(r.title, i)); });
labels();
setQuality(lowPower);
showRoom(ROOMS[0].scene, ROOMS[0].assets);
if (['127.0.0.1', 'localhost'].includes(location.hostname)) {
  await poll();
  if (helper?.rooms.length) await openSaved(helper.rooms[0]);   // the newest room made on this computer
}
$('cover').hidden = true;
requestAnimationFrame(frame);
