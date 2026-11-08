// 3D control view (three.js). World axes: x = east, y = north, z = up.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const C = {
  bg: 0x0d1117,
  grid1: 0x1d2630, grid2: 0x161d26,
  lowZ: new THREE.Color(0x56697d), highZ: new THREE.Color(0xc2d2e2),
  cut: new THREE.Color(0xd09a52),
  fill: new THREE.Color(0x9a6a3a),     // material placed above the original ground (heaps, windrows, spread)
  // Excavator: construction-yellow body, black undercarriage, steel bucket
  track: 0x26292c, cab: 0xd9a21f, boom: 0xd29a1c, arm: 0xc8911a, bucket: 0x50555b,
  cwt: 0x3a3e43, cabin: 0x2f3b45, imu: 0x45b3c4,
  plan: 0x4da3c7, target: 0xc3a33c, tipTrail: 0x5fa36e,
  // Dump truck: red cab, black chassis, blue-grey steel bed (distinct from the excavator)
  truckBody: 0x1f2226, truckCab: 0xb23a2e, truckBed: 0x7d8a96,
  truckTire: 0x2b3037, soil: new THREE.Color(0x8a6b45),
  resOk: new THREE.Color(0x4a8f63),    // within tolerance
  resHi: new THREE.Color(0xc49a4e),    // material remaining
  resOver: new THREE.Color(0xb5554a),  // overcut
  slamPt: new THREE.Color(0x7f93a8),
};

export class Viewport {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    this.opts = Object.assign(
      { pointSize: 0.085, showGrid: true, showPoints: true, showPlan: true,
        showMachine: true, showTruck: true, showResidual: true, showSlam: false, follow: false },
      opts);
    this.onPick = opts.onPick || (() => {});

    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: false });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(C.bg, 1);

    this.scene = new THREE.Scene();
    this.scene.fog = new THREE.Fog(C.bg, 62, 150);

    this.camera = new THREE.PerspectiveCamera(46, 1, 0.1, 400);
    this.camera.up.set(0, 0, 1);
    this.homePos = new THREE.Vector3(18, -16, 13);
    this.homeTarget = new THREE.Vector3(2, 0, 0);
    this.camera.position.copy(this.homePos);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    this.controls.target.copy(this.homeTarget);
    this.controls.maxPolarAngle = Math.PI * 0.495;
    this.controls.minDistance = 4;
    this.controls.maxDistance = 120;

    this._lights();
    this._grid();
    this.machineKind = null;
    this.machine = null;
    this._truck();
    this._planGroup();
    this._residualGroup();
    this._trail();

    this.raycaster = new THREE.Raycaster();
    this.raycaster.params.Points.threshold = 0.22;
    this.pointer = new THREE.Vector2();
    canvas.addEventListener('pointerdown', (e) => this._pick(e));

    this._loop = this._loop.bind(this);
    requestAnimationFrame(this._loop);
  }

  // ───────────────────────────────────────────────── base scene
  _lights() {
    this.scene.add(new THREE.HemisphereLight(0x8fa0b4, 0x1a222c, 1.05));
    const key = new THREE.DirectionalLight(0xdfe8f2, 0.85);
    key.position.set(22, -18, 30);
    this.scene.add(key);
    const fill = new THREE.DirectionalLight(0x6f7f92, 0.35);
    fill.position.set(-20, 16, 12);
    this.scene.add(fill);
  }

  _grid() {
    this.grid = new THREE.GridHelper(60, 60, C.grid1, C.grid2);
    this.grid.rotation.x = Math.PI / 2;      // lay flat for z-up
    this.grid.position.z = -0.02;
    this.scene.add(this.grid);

    const ax = new THREE.Group();
    const mk = (dir, color) => {
      const g = new THREE.BufferGeometry().setFromPoints(
        [new THREE.Vector3(0, 0, 0), dir.clone().multiplyScalar(4)]);
      return new THREE.Line(g, new THREE.LineBasicMaterial({ color }));
    };
    ax.add(mk(new THREE.Vector3(1, 0, 0), 0x9c6b63));
    ax.add(mk(new THREE.Vector3(0, 1, 0), 0x6b8f6b));
    ax.add(mk(new THREE.Vector3(0, 0, 1), 0x63809c));
    ax.position.z = 0.01;
    this.axes = ax;
    this.scene.add(ax);
  }

  // ───────────────────────────────────────────────── machine models (one per kind)
  _buildMachine(kind) {
    if (this.machine) {
      this.scene.remove(this.machine);
      this.machine.traverse((o) => { o.geometry?.dispose(); o.material?.dispose?.(); });
    }
    this.machineKind = kind;
    const g = new THREE.Group();
    g.userData.kind = 'machine';
    if (kind === 'excavator') this._buildExcavator(g);
    else if (kind === 'dozer') this._buildDozer(g);
    else if (kind === 'roller') this._buildRoller(g);
    else this._buildVehicle(g, { len: 4, wid: 2.4, hgt: 1.6, color: C.cab });
    this.machine = g;
    this.machine.visible = this.opts.showMachine;
    this.scene.add(g);
  }

  _buildExcavator(g) {
    const mat = (c) => new THREE.MeshStandardMaterial(
      { color: c, roughness: 0.78, metalness: 0.12, flatShading: true });

    this.tracks = new THREE.Mesh(new THREE.BoxGeometry(4.6, 3.0, 0.82), mat(C.track));
    this.tracks.position.z = 0.41;
    g.add(this.tracks);

    this.upper = new THREE.Group();
    const cab = new THREE.Mesh(new THREE.BoxGeometry(3.0, 2.6, 1.55), mat(C.cab));
    cab.position.set(-0.1, 0, 1.62);
    this.upper.add(cab);
    const cwt = new THREE.Mesh(new THREE.BoxGeometry(1.3, 2.5, 1.2), mat(C.cwt));
    cwt.position.set(-1.9, 0, 1.45);
    this.upper.add(cwt);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(1.25, 1.1, 1.5), mat(C.cabin));
    cabin.position.set(0.55, 0.78, 3.1);
    this.upper.add(cabin);

    // Cab roof: 2 LiDARs (left/right) + 2 RTK GNSS antennas (front/rear)
    const sensorMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e0, roughness: 0.4 });
    const mkSensor = (geo, pos) => {
      const m = new THREE.Mesh(geo, sensorMat); m.position.set(...pos); this.upper.add(m); return m;
    };
    const lidarGeo = new THREE.CylinderGeometry(0.12, 0.12, 0.2, 14);
    lidarGeo.rotateX(Math.PI / 2);
    mkSensor(lidarGeo, [0.55, 1.34, 3.95]);
    mkSensor(lidarGeo, [0.55, 0.22, 3.95]);
    const gnssGeo = new THREE.CylinderGeometry(0.17, 0.2, 0.09, 16);
    gnssGeo.rotateX(Math.PI / 2);
    mkSensor(gnssGeo, [1.75, 0.78, 3.92]);
    mkSensor(gnssGeo, [-0.65, 0.78, 3.92]);

    g.add(this.upper);

    this.boomM = this._seg(0.30, C.boom);
    this.armM = this._seg(0.24, C.arm);
    this.bucketM = this._seg(0.30, C.bucket);
    g.add(this.boomM, this.armM, this.bucketM);

    // markers for the 3 IMUs
    this.imuMarks = [0, 1, 2].map(() => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(0.22, 0.22, 0.12),
        new THREE.MeshStandardMaterial({ color: C.imu, roughness: 0.5 }));
      g.add(m); return m;
    });
  }

  // Tracked/wheeled vehicle body shared by the dozer and the roller. Local frame:
  // +x forward, z up from the ground contact. Parts are positioned in setPose.
  _buildVehicle(g, { len, wid, hgt, color, tracks = true }) {
    const mat = (c, r = 0.8) => new THREE.MeshStandardMaterial(
      { color: c, roughness: r, metalness: 0.12, flatShading: true });
    this.vehicle = new THREE.Group();
    const body = new THREE.Mesh(new THREE.BoxGeometry(len * 0.72, wid * 0.8, hgt * 0.55), mat(color));
    body.position.set(-len * 0.05, 0, hgt * 0.65);
    this.vehicle.add(body);
    const cabin = new THREE.Mesh(new THREE.BoxGeometry(len * 0.3, wid * 0.6, hgt * 0.55), mat(C.cabin));
    cabin.position.set(-len * 0.12, 0, hgt * 1.2);
    this.vehicle.add(cabin);
    const sensorMat = new THREE.MeshStandardMaterial({ color: 0xcbd5e0, roughness: 0.4 });
    const lidarGeo = new THREE.CylinderGeometry(0.11, 0.11, 0.18, 14);
    lidarGeo.rotateX(Math.PI / 2);
    for (const y of [wid * 0.28, -wid * 0.28]) {
      const m = new THREE.Mesh(lidarGeo, sensorMat); m.position.set(0, y, hgt * 1.5); this.vehicle.add(m);
    }
    if (tracks) {
      for (const y of [wid / 2 + 0.2, -wid / 2 - 0.2]) {
        const tr = new THREE.Mesh(new THREE.BoxGeometry(len, 0.5, 0.7), mat(C.track, 0.95));
        tr.position.set(0, y, 0.35);
        this.vehicle.add(tr);
      }
    }
    g.add(this.vehicle);
  }

  _buildDozer(g) {
    this._buildVehicle(g, { len: 4.4, wid: 2.3, hgt: 1.6, color: C.cab });
    const mat = (c) => new THREE.MeshStandardMaterial({ color: c, roughness: 0.7, metalness: 0.2, flatShading: true });
    // Blade: a curved plate approximated by a box, hinged on push arms ahead of the tracks
    this.blade = new THREE.Group();
    const plate = new THREE.Mesh(new THREE.BoxGeometry(0.18, 1, 1), mat(0x8a93a0));   // steel blade, distinct from the tracks
    plate.position.set(0.09, 0, 0.5);
    this.blade.add(plate);
    this.bladePlate = plate;
    for (const y of [0.9, -0.9]) {
      const arm = new THREE.Mesh(new THREE.BoxGeometry(2.0, 0.14, 0.14), mat(C.arm));
      arm.position.set(-1.0, y, 0.55);
      this.blade.add(arm);
    }
    // Material carried in front of the blade: a half-ellipsoid whose size follows the blade load
    this.bladePile = new THREE.Mesh(new THREE.SphereGeometry(1, 16, 10, 0, Math.PI * 2, 0, Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: C.soil, roughness: 0.95, flatShading: true }));
    this.bladePile.rotation.x = Math.PI / 2;        // flat side down
    this.bladePile.visible = false;
    this.blade.add(this.bladePile);
    this.vehicle.add(this.blade);
  }

  _buildRoller(g) {
    this._buildVehicle(g, { len: 3.4, wid: 2.0, hgt: 1.5, color: C.cab, tracks: false });
    const mat = (c, r = 0.6) => new THREE.MeshStandardMaterial({ color: c, roughness: r, metalness: 0.25, flatShading: true });
    // Front smooth drum, rear rubber tyres
    // Cylinder axis = local Y = the vehicle's lateral axis, so the drum lies across the machine
    const drumGeo = new THREE.CylinderGeometry(0.75, 0.75, 1, 24);
    this.drum = new THREE.Mesh(drumGeo, mat(C.bucket, 0.35));
    this.vehicle.add(this.drum);
    // Yoke over the drum and the rear tyres
    this.drumFrame = new THREE.Mesh(new THREE.BoxGeometry(1.0, 1, 0.25), mat(C.arm));
    this.vehicle.add(this.drumFrame);
    this.rollerTyres = [1, -1].map((s) => {
      const m = new THREE.Mesh(new THREE.CylinderGeometry(0.65, 0.65, 0.5, 16), mat(C.truckTire, 0.95));
      m.position.set(-1.3, s * 0.75, 0.65);
      this.vehicle.add(m); return m;
    });
  }

  _seg(radius, color) {
    const geo = new THREE.CylinderGeometry(radius, radius * 0.8, 1, 10);
    geo.translate(0, 0.5, 0);                  // move the origin to one end
    return new THREE.Mesh(geo, new THREE.MeshStandardMaterial(
      { color, roughness: 0.72, metalness: 0.15, flatShading: true }));
  }

  // ───────────────────────────────────────────────── dump truck
  // Local frame: +x = truck forward, z from ground. Bed floor and rim heights
  // follow bed_floor_z / rim_z from the server every frame.
  _truck() {
    const g = new THREE.Group();
    const mat = (c, r = 0.8) => new THREE.MeshStandardMaterial(
      { color: c, roughness: r, metalness: 0.1, flatShading: true });

    this.truckChassis = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 0.34), mat(C.truckBody));
    g.add(this.truckChassis);

    this.truckCab = new THREE.Mesh(new THREE.BoxGeometry(1.85, 2.3, 1.9), mat(C.truckCab, 0.65));
    g.add(this.truckCab);

    // Bed: floor + four walls (front/rear/left/right)
    this.bedGroup = new THREE.Group();
    this.bedFloor = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 0.12), mat(C.truckBed));
    this.bedGroup.add(this.bedFloor);
    this.bedWalls = [0, 1, 2, 3].map(() => {
      const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mat(C.truckBed, 0.85));
      this.bedGroup.add(m); return m;
    });
    g.add(this.bedGroup);

    // Loaded soil; its thickness grows with the fill ratio
    this.bedSoil = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1),
      new THREE.MeshStandardMaterial({ color: C.soil, roughness: 0.95, flatShading: true }));
    g.add(this.bedSoil);

    this.truckWheels = [0, 1, 2, 3, 4, 5].map(() => {
      const geo = new THREE.CylinderGeometry(0.52, 0.52, 0.36, 14);
      const m = new THREE.Mesh(geo, mat(C.truckTire, 0.95));
      g.add(m); return m;
    });

    g.userData.kind = 'truck';
    this.truckGroup = g;
    g.visible = false;
    this.scene.add(g);
  }

  setTruck(t) {
    if (!t) { if (this.truckGroup) this.truckGroup.visible = false; return; }
    this.truckMeta = t;
    const g = this.truckGroup;
    g.visible = this.opts.showTruck !== false;
    g.position.set(t.x, t.y, t.ground_z || 0);
    g.rotation.z = (t.heading_deg || 0) * Math.PI / 180;

    const L = t.bed_len_m, W = t.bed_wid_m;
    const gz = t.ground_z || 0;                       // the group already sits on the ground
    const floor = t.bed_floor_z - gz, rim = t.rim_z - gz;
    const wallH = Math.max(0.1, rim - floor);
    const th = 0.09;                                  // wall thickness

    this.truckChassis.scale.set(L + 2.6, W + 0.2, 1);
    this.truckChassis.position.set(0.1, 0, floor - 0.2);

    this.truckCab.position.set(L / 2 + 1.35, 0, floor + 0.05);

    this.bedFloor.scale.set(L, W, 1);
    this.bedFloor.position.set(0, 0, floor - 0.06);
    const walls = [
      [L / 2 + th / 2, 0, th, W, wallH],            // front
      [-L / 2 - th / 2, 0, th, W, wallH],           // rear
      [0, W / 2 + th / 2, L + th * 2, th, wallH],   // left
      [0, -W / 2 - th / 2, L + th * 2, th, wallH],  // right
    ];
    walls.forEach((w, i) => {
      const m = this.bedWalls[i];
      m.scale.set(w[2], w[3], w[4]);
      m.position.set(w[0], w[1], floor + wallH / 2);
    });

    const fill = Math.min(1, Math.max(0, t.fill_ratio || 0));
    if (fill > 0.001) {
      const h = Math.max(0.03, wallH * fill);
      this.bedSoil.visible = true;
      this.bedSoil.scale.set(L * 0.96, W * 0.94, h);
      this.bedSoil.position.set(0, 0, floor + h / 2);
    } else {
      this.bedSoil.visible = false;
    }

    const axles = [L / 2 + 1.35, -L / 2 + 0.7, -L / 2 + 1.75];
    this.truckWheels.forEach((m, i) => {
      const ax = axles[i >> 1], side = (i % 2 === 0 ? 1 : -1);
      m.rotation.set(Math.PI / 2, 0, 0);
      m.position.set(ax, side * (W / 2 + 0.12), 0.52);
    });
  }

  _planGroup() {
    this.planGroup = new THREE.Group();
    this.scene.add(this.planGroup);
    const tg = new THREE.Group();
    const ring = new THREE.Mesh(
      new THREE.RingGeometry(0.28, 0.42, 20),
      new THREE.MeshBasicMaterial({ color: C.target, side: THREE.DoubleSide,
        transparent: true, opacity: 0.9 }));
    tg.add(ring);
    const stem = new THREE.Mesh(
      new THREE.CylinderGeometry(0.03, 0.03, 1.4, 6),
      new THREE.MeshBasicMaterial({ color: C.target }));
    stem.rotation.x = Math.PI / 2;
    stem.position.z = 0.7;
    tg.add(stem);
    this.targetMark = tg;
    this.scene.add(tg);
  }

  _residualGroup() {
    // One column per plan cell showing the remaining thickness. This is the model's objective itself.
    this.residualGroup = new THREE.Group();
    this.residualGroup.visible = this.opts.showResidual;
    this.scene.add(this.residualGroup);
    this.resGeo = new THREE.BoxGeometry(1, 1, 1);
    this.resGeo.translate(0, 0, 0.5);          // base at the bottom
    this.resMesh = null;
    this.slamPoints = null;
  }

  setResidual(payload) {
    if (!payload || !payload.cells) return;
    const cells = payload.cells;
    const tol = payload.tolerance_m ?? 0.05;
    // Sign of the residual that means work left: +1 cutting, -1 filling / compacting
    const sgn = payload.direction || 1;
    const n = cells.length;
    if (!this.resMesh || this.resMesh.count !== n) {
      if (this.resMesh) { this.residualGroup.remove(this.resMesh); this.resMesh.dispose(); }
      const mat = new THREE.MeshStandardMaterial({
        transparent: true, opacity: 0.68, roughness: 0.85, metalness: 0.0 });
      this.resMesh = new THREE.InstancedMesh(this.resGeo, mat, Math.max(n, 1));
      this.resMesh.instanceColor = new THREE.InstancedBufferAttribute(
        new Float32Array(Math.max(n, 1) * 3), 3);
      this.resMesh.userData.kind = 'residual';
      this.residualGroup.add(this.resMesh);
    }
    const m = new THREE.Matrix4();
    const c = new THREE.Color();
    const w = 0.34;
    let maxAbs = 0.001;
    for (const q of cells) maxAbs = Math.max(maxAbs, Math.abs(q[3]));
    cells.forEach((q, i) => {
      const [x, y, zPlan, resid, conf] = q;
      const work = sgn * resid;                          // > 0: material left to cut / fill / compact
      const h = Math.max(Math.abs(resid), 0.012);
      const z = resid >= 0 ? zPlan : zPlan + resid;     // the column spans surface <-> plan
      m.makeScale(w, w, h); m.setPosition(x, y, z);
      this.resMesh.setMatrixAt(i, m);
      if (work < -tol) c.copy(C.resOver);               // overcut / overfill / over-compacted
      else if (Math.abs(work) <= tol) c.copy(C.resOk);
      else c.copy(C.resOk).lerp(C.resHi, Math.min(1, work / maxAbs));
      c.multiplyScalar(0.45 + 0.55 * Math.max(0.15, conf));   // dim when confidence is low
      this.resMesh.setColorAt(i, c);
    });
    this.resMesh.count = n;
    this.resMesh.instanceMatrix.needsUpdate = true;
    if (this.resMesh.instanceColor) this.resMesh.instanceColor.needsUpdate = true;
    this.residualGroup.visible = this.opts.showResidual;
  }

  setSlamMap(payload) {
    if (!payload) return;
    const { nx, ny, step_m, origin, z, conf } = payload;
    const pts = [], cols = [];
    const c = new THREE.Color();
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const k = i * ny + j;
        if (z[k] < -90) continue;                 // unobserved cell
        pts.push(origin[0] + i * step_m, origin[1] + j * step_m, z[k] + 0.012);
        const a = Math.min(1, (conf[k] || 0) / 8);
        c.copy(C.slamPt).multiplyScalar(0.35 + 0.65 * a);
        cols.push(c.r, c.g, c.b);
      }
    }
    if (this.slamPoints) { this.scene.remove(this.slamPoints); this.slamPoints.geometry.dispose(); }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(pts), 3));
    geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(cols), 3));
    this.slamPoints = new THREE.Points(geo, new THREE.PointsMaterial({
      size: this.opts.pointSize * 0.9, vertexColors: true, sizeAttenuation: true }));
    this.slamPoints.userData.kind = 'slam';
    this.slamPoints.visible = this.opts.showSlam;
    this.scene.add(this.slamPoints);
  }

  _trail() {
    this.trailPts = [];
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(3 * 600), 3));
    geo.setDrawRange(0, 0);
    this.trail = new THREE.Line(geo, new THREE.LineBasicMaterial(
      { color: C.tipTrail, transparent: true, opacity: 0.55 }));
    this.scene.add(this.trail);
  }

  // ───────────────────────────────────────────────── terrain
  setTerrain(payload) {
    if (!payload) return;
    this.terrainMeta = payload;
    const { nx, ny, step_m, origin, z, z0, zmin, zmax } = payload;
    const n = nx * ny;
    const pos = new Float32Array(n * 3);
    const col = new Float32Array(n * 3);
    const span = Math.max(1e-6, zmax - zmin);
    const c = new THREE.Color();
    let k = 0;
    for (let i = 0; i < nx; i++) {
      for (let j = 0; j < ny; j++) {
        const idx = i * ny + j;
        const x = origin[0] + i * step_m;
        const y = origin[1] + j * step_m;
        const zz = z[idx];
        pos[k] = x; pos[k + 1] = y; pos[k + 2] = zz;
        const tnorm = (zz - zmin) / span;
        c.copy(C.lowZ).lerp(C.highZ, tnorm);
        const dug = (z0[idx] - zz);
        if (dug > 0.02) c.lerp(C.cut, Math.min(1, dug / 0.6) * 0.8);
        else if (dug < -0.02) c.lerp(C.fill, Math.min(1, -dug / 0.6) * 0.9);
        col[k] = c.r; col[k + 1] = c.g; col[k + 2] = c.b;
        k += 3;
      }
    }
    if (!this.points) {
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
      geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
      this.points = new THREE.Points(geo, new THREE.PointsMaterial({
        size: this.opts.pointSize, vertexColors: true, sizeAttenuation: true }));
      this.points.userData.kind = 'terrain';
      this.scene.add(this.points);
    } else {
      const g = this.points.geometry;
      if (g.attributes.position.count !== n) {
        g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
        g.setAttribute('color', new THREE.BufferAttribute(col, 3));
      } else {
        g.attributes.position.array.set(pos);
        g.attributes.color.array.set(col);
        g.attributes.position.needsUpdate = true;
        g.attributes.color.needsUpdate = true;
      }
      g.computeBoundingSphere();
    }
    this.points.visible = this.opts.showPoints;
  }

  // ───────────────────────────────────────────────── plan pie sector
  setPlan(mesh) {
    if (!mesh) return;
    this.planMeta = mesh;
    while (this.planGroup.children.length) {
      const c = this.planGroup.children.pop();
      c.geometry?.dispose(); c.material?.dispose();
    }
    const { top, bottom, arc_steps } = mesh;
    const V = (a) => new THREE.Vector3(a[0], a[1], a[2]);
    const verts = [];
    const quad = (a, b, c, d) => { verts.push(a, b, c, a, c, d); };

    for (let s = 0; s < arc_steps - 1; s++) {
      const i0 = s * 2, i1 = (s + 1) * 2;
      const bi0 = V(bottom[i0]), bo0 = V(bottom[i0 + 1]);
      const bi1 = V(bottom[i1]), bo1 = V(bottom[i1 + 1]);
      const ti0 = V(top[i0]), to0 = V(top[i0 + 1]);
      const ti1 = V(top[i1]), to1 = V(top[i1 + 1]);
      quad(bi0, bo0, bo1, bi1);     // floor (plan surface)
      quad(bo0, to0, to1, bo1);     // outer wall
      quad(ti0, bi0, bi1, ti1);     // inner wall
    }
    // end caps
    const endCap = (i) => {
      const bi = V(bottom[i]), bo = V(bottom[i + 1]);
      const ti = V(top[i]), to = V(top[i + 1]);
      quad(bi, bo, to, ti);
    };
    endCap(0);
    endCap((arc_steps - 1) * 2);

    const geo = new THREE.BufferGeometry().setFromPoints(verts);
    geo.computeVertexNormals();
    const body = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({
      color: C.plan, transparent: true, opacity: 0.16, side: THREE.DoubleSide,
      roughness: 0.9, depthWrite: false }));
    body.userData.kind = 'plan';
    this.planGroup.add(body);

    const outline = [];
    for (let s = 0; s < arc_steps - 1; s++) {
      const i0 = s * 2, i1 = (s + 1) * 2;
      outline.push(V(bottom[i0]), V(bottom[i1]));
      outline.push(V(bottom[i0 + 1]), V(bottom[i1 + 1]));
      outline.push(V(top[i0]), V(top[i1]));
      outline.push(V(top[i0 + 1]), V(top[i1 + 1]));
    }
    for (const i of [0, (arc_steps - 1) * 2]) {
      outline.push(V(bottom[i]), V(bottom[i + 1]));
      outline.push(V(top[i]), V(top[i + 1]));
      outline.push(V(bottom[i]), V(top[i]));
      outline.push(V(bottom[i + 1]), V(top[i + 1]));
    }
    const lgeo = new THREE.BufferGeometry().setFromPoints(outline);
    const lines = new THREE.LineSegments(lgeo, new THREE.LineBasicMaterial(
      { color: C.plan, transparent: true, opacity: 0.6 }));
    lines.userData.kind = 'plan';
    this.planGroup.add(lines);
    this.planGroup.visible = this.opts.showPlan;
  }

  // ───────────────────────────────────────────────── machine pose
  setPose(pose, opInfo) {
    if (!pose) return;
    if (pose.kind !== this.machineKind) this._buildMachine(pose.kind);
    const P = (a) => new THREE.Vector3(a[0], a[1], a[2]);
    // Follow camera: keep the orbit target on the machine body (travelling machines leave the origin)
    const b = pose.body || { x: 0, y: 0, z: 0 };
    const bodyPos = new THREE.Vector3(b.x || 0, b.y || 0, (b.z || 0) + 1.0);
    if (this.opts.follow) {
      const d = bodyPos.clone().sub(this.controls.target);
      this.camera.position.add(d);
      this.controls.target.copy(bodyPos);
    }
    this.lastBody = bodyPos;
    let tp;
    if (pose.kind === 'excavator') {
      const sw = (pose.swing_deg || 0) * Math.PI / 180;
      this.upper.rotation.z = sw;
      const pivot = P(pose.pivot), bt = P(pose.boom_tip), at = P(pose.arm_tip);
      tp = P(pose.tip);
      this._place(this.boomM, pivot, bt);
      this._place(this.armM, bt, at);
      this._place(this.bucketM, at, tp);
      this.imuMarks[0].position.copy(pivot.clone().lerp(bt, 0.55));
      this.imuMarks[1].position.copy(bt.clone().lerp(at, 0.5));
      this.imuMarks[2].position.copy(at.clone().lerp(tp, 0.45));
    } else {
      tp = this._poseVehicle(pose);
    }
    this.machine.visible = this.opts.showMachine;

    this.trailPts.push(tp.clone());
    if (this.trailPts.length > 600) this.trailPts.shift();
    const arr = this.trail.geometry.attributes.position.array;
    this.trailPts.forEach((v, i) => { arr[i * 3] = v.x; arr[i * 3 + 1] = v.y; arr[i * 3 + 2] = v.z; });
    this.trail.geometry.attributes.position.needsUpdate = true;
    this.trail.geometry.setDrawRange(0, this.trailPts.length);

    const tgt = opInfo?.target;
    if (tgt) {
      this.targetMark.visible = this.opts.showPlan;
      this.targetMark.position.set(tgt[0], tgt[1], tgt[2] + 0.02);
    } else {
      this.targetMark.visible = false;
    }
  }

  // Vehicle pose: body {x, y, z, heading_deg, pitch_deg} plus tool-specific parts.
  _poseVehicle(pose) {
    const b = pose.body || {};
    this.vehicle.position.set(b.x || 0, b.y || 0, b.z || 0);
    this.vehicle.rotation.set(0, -(b.pitch_deg || 0) * Math.PI / 180, (b.heading_deg || 0) * Math.PI / 180, 'ZYX');
    if (pose.kind === 'dozer' && this.blade) {
      const bl = pose.blade || {};
      const W = bl.width_m || 3.4, H = bl.height_m || 1.0;
      this.bladePlate.scale.set(1, W, H);
      this.blade.position.set(bl.offset_m || 2.6, 0, bl.lift_m || 0);
      this.blade.rotation.set((bl.tilt_deg || 0) * Math.PI / 180, 0, 0);
      const load = bl.load_m3 || 0;
      if (load > 0.05) {
        // volume of a half-ellipsoid = (2/3) pi a b c; keep the width at the blade, grow length and height
        const a = W * 0.45, bc = Math.sqrt(load / ((2 / 3) * Math.PI * a) / 0.6);
        this.bladePile.visible = true;
        this.bladePile.scale.set(bc, a, bc * 0.6);
        this.bladePile.position.set(0.18 + bc * 0.55, 0, 0);
      } else {
        this.bladePile.visible = false;
      }
    }
    if (pose.kind === 'roller' && this.drum) {
      const d = pose.drum || {};
      const W = d.width_m || 2.1, R = d.radius_m || 0.75;
      this.drum.scale.set(R / 0.75, W, R / 0.75);
      this.drum.position.set(d.offset_m || 1.3, 0, R);
      this.drum.rotation.y = -(d.angle_deg || 0) * Math.PI / 180;   // rolls as it travels
      this.drumFrame.scale.set(1, W + 0.3, 1);
      this.drumFrame.position.set(d.offset_m || 1.3, 0, R + 0.35);
    }
    const tool = pose.tool || [b.x || 0, b.y || 0, b.z || 0];
    return new THREE.Vector3(tool[0], tool[1], tool[2]);
  }

  clearTrail() {
    this.trailPts = [];
    this.trail.geometry.setDrawRange(0, 0);
  }

  _place(mesh, a, b) {
    const d = new THREE.Vector3().subVectors(b, a);
    const len = Math.max(d.length(), 1e-4);
    mesh.position.copy(a);
    mesh.scale.set(1, len, 1);
    mesh.quaternion.setFromUnitVectors(new THREE.Vector3(0, 1, 0), d.clone().normalize());
  }

  // ───────────────────────────────────────────────── selection / visibility toggles
  _pick(ev) {
    const r = this.canvas.getBoundingClientRect();
    this.pointer.x = ((ev.clientX - r.left) / r.width) * 2 - 1;
    this.pointer.y = -((ev.clientY - r.top) / r.height) * 2 + 1;
    this.raycaster.setFromCamera(this.pointer, this.camera);
    const targets = [];
    if (this.points?.visible) targets.push(this.points);
    if (this.planGroup.visible) targets.push(...this.planGroup.children);
    if (this.residualGroup?.visible && this.resMesh) targets.push(this.resMesh);
    if (this.slamPoints?.visible) targets.push(this.slamPoints);
    if (this.machine?.visible) targets.push(this.machine);
    const hits = this.raycaster.intersectObjects(targets, true);
    if (!hits.length) { this.onPick(null); return; }
    const h = hits[0];
    let kind = h.object.userData.kind;
    if (!kind) {
      let o = h.object;
      while (o && !kind) { kind = o.userData?.kind; o = o.parent; }
    }
    if (!kind) kind = 'machine';
    this.onPick({ kind, point: h.point.toArray().map((v) => +v.toFixed(3)),
                  distance: +h.distance.toFixed(2) });
  }

  setOption(key, value) {
    this.opts[key] = value;
    if (key === 'showGrid') { this.grid.visible = value; this.axes.visible = value; }
    if (key === 'showPoints' && this.points) this.points.visible = value;
    if (key === 'showPlan') { this.planGroup.visible = value; this.targetMark.visible = value; }
    if (key === 'showMachine' && this.machine) this.machine.visible = value;
    if (key === 'showTruck' && this.truckGroup) {
      this.truckGroup.visible = value && !!this.truckMeta;
    }
    if (key === 'showResidual' && this.residualGroup) this.residualGroup.visible = value;
    if (key === 'showSlam' && this.slamPoints) this.slamPoints.visible = value;
    if (key === 'pointSize' && this.points) this.points.material.size = value;
    if (key === 'follow' && value && this.lastBody) {
      const d = this.lastBody.clone().sub(this.controls.target);
      this.camera.position.add(d);
      this.controls.target.copy(this.lastBody);
    }
  }

  resetCamera() {
    this.camera.position.copy(this.homePos);
    this.controls.target.copy(this.homeTarget);
    this.controls.update();
  }

  resize() {
    const w = this.canvas.clientWidth || 1;
    const h = this.canvas.clientHeight || 1;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
  }

  _loop() {
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
    requestAnimationFrame(this._loop);
  }
}
