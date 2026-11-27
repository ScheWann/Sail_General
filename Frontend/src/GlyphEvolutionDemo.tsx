import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { ComponentRef, ReactNode } from "react";
import { Canvas, useThree } from "@react-three/fiber";
import { OrbitControls, Line } from "@react-three/drei";
import * as THREE from "three";

type Vec3 = [number, number, number];

// ── Simulated data: 5 beads × 3 tracks ──────────────────────────────────────

const TRACK_NAMES = ["DNase", "H3K27ac", "H3K27me3"];
const TRACK_COLORS = ["#ff6b6b", "#45b7d1", "#f9ca24"];
const NUM_TRACKS = TRACK_NAMES.length;

// Normalized signal (0-1) of each track at each bead
const TRACK_VALUES = [
  [0.85, 0.7, 0.15], // bead 0: open and active
  [0.6, 0.75, 0.1],
  [0.45, 0.55, 0.25],
  [0.3, 0.3, 0.6],
  [0.2, 0.25, 0.8], // bead 4: repressed
];

// ── Layout: a gently bending chain shared by all three panels ───────────────

const BEAD_RADIUS = 5;
const BEAD_POSITIONS: Vec3[] = [
  [-62, -14, -8],
  [-33, 8, 2],
  [-2, 14, -6],
  [28, -2, 6],
  [58, 10, 0],
];
const BEAD_VECTORS = BEAD_POSITIONS.map((p) => new THREE.Vector3(...p));
const NUM_BEADS = BEAD_POSITIONS.length;
// Backbone through the bead centres, as in the viewer; bead i sits at u = i / (NUM_BEADS - 1)
const BACKBONE = new THREE.CatmullRomCurve3(BEAD_VECTORS, false, "catmullrom", 0.3);
const SAMPLES_PER_SPAN = 64;
// Chain coordinate of every sample, in beads: bead i lands exactly on sample i * SAMPLES_PER_SPAN
const SAMPLE_S = Array.from({ length: (NUM_BEADS - 1) * SAMPLES_PER_SPAN + 1 }, (_, k) => k / SAMPLES_PER_SPAN);

// Radial ribbons (b, c)
const RING_BASE_RADIUS = BEAD_RADIUS * 1.1;
const MAX_EXTENSION = 18;
const RIBBON_SUBDIVISIONS = 64;

// Stacked area (a): a flat chart standing upright on the chain, starting on top of the beads
const STACK_BASE = BEAD_RADIUS;
const STACK_SCALE = 9;
const WORLD_UP = new THREE.Vector3(0, 0, 1);

const BACKGROUND = "#0a1929";
const VIEW_DIRECTION = new THREE.Vector3(-0.35, -0.85, 0.4).normalize();
// The chain carries on past both end beads: a dashed backbone tail leaves each, along the chain
const TAIL_LENGTH = 16;
const CHAIN_TAILS = [
  { bead: BEAD_VECTORS[0], direction: BACKBONE.getTangent(0).negate() },
  { bead: BEAD_VECTORS[NUM_BEADS - 1], direction: BACKBONE.getTangent(1) },
].map(({ bead, direction }) => [
  bead.clone().addScaledVector(direction, BEAD_RADIUS),
  bead.clone().addScaledVector(direction, BEAD_RADIUS + TAIL_LENGTH),
]);

const CHAIN_CENTER = new THREE.Box3().setFromPoints(BEAD_VECTORS).getCenter(new THREE.Vector3());
/** Radius of the sphere every panel's content fits in. */
const VIEW_RADIUS = Math.max(...[...BEAD_VECTORS, ...CHAIN_TAILS.map(([, end]) => end)].map((p) => p.distanceTo(CHAIN_CENTER))) + 4;

// ── Geometry helpers ────────────────────────────────────────────────────────

/** Value of a track at chain coordinate s, on a Catmull-Rom curve through the beads' values. */
function trackValue(track: number, s: number): number {
  const n = TRACK_VALUES.length;
  const clamped = Math.min(Math.max(s, 0), n - 1);
  const i = Math.min(Math.floor(clamped), n - 2);
  const t = clamped - i;
  const v = (k: number) => TRACK_VALUES[Math.min(Math.max(k, 0), n - 1)][track];
  const [p0, p1, p2, p3] = [v(i - 1), v(i), v(i + 1), v(i + 2)];
  const value = 0.5 * (
    2 * p1
    + (p2 - p0) * t
    + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t
    + (3 * p1 - p0 - 3 * p2 + p3) * t * t * t
  );
  return Math.min(Math.max(value, 0), 1);
}

const signalRadius = (value: number) => RING_BASE_RADIUS + value * MAX_EXTENSION;

const trackIndices = TRACK_NAMES.map((_, t) => t);

const CHAIN_POINTS = SAMPLE_S.map((s) => BACKBONE.getPoint(s / (NUM_BEADS - 1)));

/** Point at height h above sample k, on the upright surface the stacked area is drawn on. */
function stackPoint(k: number, h: number): Vec3 {
  const point = CHAIN_POINTS[k];
  return [point.x, point.y, point.z + h];
}

/**
 * Ring of track vertices around each bead, as in the viewer: the ring faces along the chain
 * (next bead - previous bead), and a fixed reference direction keeps its orientation consistent.
 */
const BEAD_RINGS = BEAD_VECTORS.map((center, bead) => {
  const prev = BEAD_VECTORS[Math.max(bead - 1, 0)];
  const next = BEAD_VECTORS[Math.min(bead + 1, NUM_BEADS - 1)];
  const tangent = next.clone().sub(prev).normalize();
  const right = new THREE.Vector3().crossVectors(tangent, WORLD_UP).normalize();
  const up = new THREE.Vector3().crossVectors(right, tangent).normalize();
  const ringPoint = (track: number, radius: number) => {
    const angle = (track / NUM_TRACKS) * Math.PI * 2;
    return center.clone().addScaledVector(right, Math.cos(angle) * radius).addScaledVector(up, Math.sin(angle) * radius);
  };
  return {
    baseline: trackIndices.map((track) => ringPoint(track, RING_BASE_RADIUS)),
    actual: trackIndices.map((track) => ringPoint(track, signalRadius(TRACK_VALUES[bead][track]))),
  };
});

/**
 * Edges of each track's ribbon: one Catmull-Rom curve through the beads' baseline vertices and one
 * through their signal vertices. Bead i lands exactly on sample i * RIBBON_SUBDIVISIONS.
 */
const RIBBON_EDGES = trackIndices.map((track) => {
  const edge = (points: THREE.Vector3[]) =>
    new THREE.CatmullRomCurve3(points, false, "catmullrom", 0.3).getPoints((NUM_BEADS - 1) * RIBBON_SUBDIVISIONS);
  return {
    baseline: edge(BEAD_RINGS.map((ring) => ring.baseline[track])),
    actual: edge(BEAD_RINGS.map((ring) => ring.actual[track])),
  };
});

const RIBBON_QUADS = Array.from({ length: (NUM_BEADS - 1) * RIBBON_SUBDIVISIONS }, (_, i) => i);

/**
 * Whether ribbon quad i (between samples i and i + 1) runs over a bead: its stretch of backbone lies
 * inside the bead's diameter. (b) leaves these quads out; (c) draws them lighter.
 */
const QUAD_ON_BEAD = RIBBON_QUADS.map((i) => {
  const nearestBead = BEAD_VECTORS[Math.round((i + 0.5) / RIBBON_SUBDIVISIONS)];
  const backbonePoint = BACKBONE.getPoint((i + 0.5) / RIBBON_QUADS.length);
  return backbonePoint.distanceTo(nearestBead) < BEAD_RADIUS;
});

function lighter(color: THREE.Color): THREE.Color {
  const { h, s, l } = color.getHSL({ h: 0, s: 0, l: 0 });
  return new THREE.Color().setHSL(h, s, Math.min(1, l * 1.5));
}

/** Quad i of a track's ribbon, between samples i and i + 1. */
type RibbonQuad = { track: number; i: number; color: THREE.Color };

function trianglesGeometry(positions: number[], colors?: number[]): THREE.BufferGeometry {
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute("position", new THREE.Float32BufferAttribute(positions, 3));
  if (colors) geometry.setAttribute("color", new THREE.Float32BufferAttribute(colors, 3));
  return geometry;
}

function ribbonGeometry(quads: RibbonQuad[]): THREE.BufferGeometry {
  const positions: number[] = [];
  const colors: number[] = [];
  for (const { track, i, color } of quads) {
    const { baseline, actual } = RIBBON_EDGES[track];
    const corners = [baseline[i], baseline[i + 1], actual[i + 1], actual[i]];
    for (const c of [0, 1, 2, 0, 2, 3]) {
      positions.push(corners[c].x, corners[c].y, corners[c].z);
      colors.push(color.r, color.g, color.b);
    }
  }
  return trianglesGeometry(positions, colors);
}

/** (b) The ribbons left out over the width of each bead: the band breaks at every bead. */
function segmentedRibbonQuads(): RibbonQuad[] {
  return trackIndices.flatMap((track) => {
    const color = new THREE.Color(TRACK_COLORS[track]);
    return QUAD_ON_BEAD.flatMap((onBead, i) => (onBead ? [] : [{ track, i, color }]));
  });
}

/** (c) The same ribbons unbroken, lighter over the width of each bead. */
function continuousRibbonQuads(): RibbonQuad[] {
  return trackIndices.flatMap((track) => {
    const base = new THREE.Color(TRACK_COLORS[track]);
    const onBeadColor = lighter(base);
    return QUAD_ON_BEAD.map((onBead, i) => ({ track, i, color: onBead ? onBeadColor : base }));
  });
}

/** Lower and upper edge of every stacked layer at every sample. */
function stackBounds(): Array<Array<[number, number]>> {
  return SAMPLE_S.map((s) => {
    let top = STACK_BASE;
    return trackIndices.map((track): [number, number] => {
      const lower = top;
      top += trackValue(track, s) * STACK_SCALE;
      return [lower, top];
    });
  });
}

const STACK_BOUNDS = stackBounds();

// ── Scene pieces ────────────────────────────────────────────────────────────

function Chain() {
  return (
    <>
      <Line points={CHAIN_POINTS} color="#ffffff" lineWidth={3} />
      {CHAIN_TAILS.map((points, i) => (
        <Line key={i} points={points} color="#ffffff" lineWidth={2} dashed dashSize={2} gapSize={1.5} />
      ))}
      {BEAD_POSITIONS.map((position, i) => (
        <mesh key={i} position={position}>
          <sphereGeometry args={[BEAD_RADIUS, 32, 32]} />
          <meshStandardMaterial color="#c4d4e8" metalness={0.2} roughness={0.4} transparent opacity={0.9} emissive="#334455" />
        </mesh>
      ))}
    </>
  );
}

/** (a) The tracks as a continuous stacked area chart standing upright on the chain, following its bends. */
function StackedArea() {
  const layers = useMemo(() => trackIndices.map((track) => {
    const positions: number[] = [];
    for (let k = 0; k < SAMPLE_S.length - 1; k++) {
      const [lo0, hi0] = STACK_BOUNDS[k][track];
      const [lo1, hi1] = STACK_BOUNDS[k + 1][track];
      const corners = [stackPoint(k, lo0), stackPoint(k + 1, lo1), stackPoint(k + 1, hi1), stackPoint(k, hi0)];
      for (const c of [0, 1, 2, 0, 2, 3]) positions.push(...corners[c]);
    }
    return trianglesGeometry(positions);
  }), []);

  useEffect(() => () => layers.forEach((geometry) => geometry.dispose()), [layers]);

  return (
    <group>
      {layers.map((geometry, track) => (
        <mesh key={track} geometry={geometry}>
          <meshBasicMaterial color={TRACK_COLORS[track]} side={THREE.DoubleSide} />
        </mesh>
      ))}
    </group>
  );
}

function Ribbons({ buildQuads }: { buildQuads: () => RibbonQuad[] }) {
  const geometry = useMemo(() => ribbonGeometry(buildQuads()), [buildQuads]);
  useEffect(() => () => geometry.dispose(), [geometry]);
  return (
    <mesh geometry={geometry}>
      <meshBasicMaterial vertexColors transparent opacity={0.8} side={THREE.DoubleSide} />
    </mesh>
  );
}

// ── Panels ──────────────────────────────────────────────────────────────────

type OrbitControlsImpl = ComponentRef<typeof OrbitControls>;

/**
 * A camera pose shared by the panels, relative to each panel's own home target (they frame different
 * content), so a turn, zoom or pan in one panel moves the others the same way.
 */
type SharedPose = { offset: THREE.Vector3; shift: THREE.Vector3 };
type PoseListener = (pose: SharedPose) => void;

function createViewSync() {
  const listeners = new Set<PoseListener>();
  return {
    subscribe(listener: PoseListener) {
      listeners.add(listener);
      return () => {
        listeners.delete(listener);
      };
    },
    publish(pose: SharedPose, source: PoseListener) {
      listeners.forEach((listener) => {
        if (listener !== source) listener(pose);
      });
    },
  };
}

type ViewSync = ReturnType<typeof createViewSync>;

/** Publishes this panel's camera whenever its controls move it, and follows the other panels'. */
function SyncedCamera({ target, sync }: { target: Vec3; sync: ViewSync }) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null;

  useEffect(() => {
    if (!controls) return;
    const home = new THREE.Vector3(...target);
    let applying = false;
    const follow: PoseListener = ({ offset, shift }) => {
      applying = true;
      controls.target.copy(home).add(shift);
      camera.position.copy(controls.target).add(offset);
      controls.update();
      applying = false;
    };
    const onChange = () => {
      if (applying) return;
      sync.publish({ offset: camera.position.clone().sub(controls.target), shift: controls.target.clone().sub(home) }, follow);
    };
    controls.addEventListener("change", onChange);
    const unsubscribe = sync.subscribe(follow);
    return () => {
      controls.removeEventListener("change", onChange);
      unsubscribe();
    };
  }, [camera, controls, target, sync]);

  return null;
}

/** Frames the panel's content once it has a size, and again on a double-click. */
function FitView({ target }: { target: Vec3 }) {
  const camera = useThree((s) => s.camera);
  const controls = useThree((s) => s.controls) as OrbitControlsImpl | null;
  const gl = useThree((s) => s.gl);
  const width = useThree((s) => s.size.width);
  const height = useThree((s) => s.size.height);
  const fitted = useRef(false);

  const fit = useCallback(() => {
    if (!(camera instanceof THREE.PerspectiveCamera) || !controls || width === 0 || height === 0) return false;
    const vHalf = THREE.MathUtils.degToRad(camera.fov) / 2;
    const hHalf = Math.atan(Math.tan(vHalf) * (width / height));
    const distance = VIEW_RADIUS / Math.sin(Math.min(vHalf, hHalf));
    controls.target.set(...target);
    camera.position.set(...target).addScaledVector(VIEW_DIRECTION, distance);
    controls.update();
    return true;
  }, [camera, controls, width, height, target]);

  useEffect(() => {
    if (!fitted.current) fitted.current = fit();
  }, [fit]);

  useEffect(() => {
    const el = gl.domElement;
    const onDoubleClick = () => fit();
    el.addEventListener("dblclick", onDoubleClick);
    return () => el.removeEventListener("dblclick", onDoubleClick);
  }, [gl, fit]);

  return null;
}

function GlyphPanel({ label, title, caption, target, sync, children }: {
  label: string;
  title: string;
  caption: string;
  target: Vec3;
  sync: ViewSync;
  children: ReactNode;
}) {
  return (
    <section style={{ position: "relative", minWidth: 0, minHeight: 0, borderRight: "1px solid rgba(100, 116, 139, 0.3)" }}>
      <Canvas
        camera={{ position: [-60, -140, 70], up: [0, 0, 1], fov: 40, near: 0.1, far: 5000 }}
        style={{ width: "100%", height: "100%", background: BACKGROUND }}
      >
        <ambientLight intensity={0.6} />
        <directionalLight position={[50, -80, 100]} intensity={0.9} />
        <directionalLight position={[-60, 60, -40]} intensity={0.4} />
        {children}
        <OrbitControls makeDefault />
        <FitView target={target} />
        <SyncedCamera target={target} sync={sync} />
      </Canvas>
      <div style={{
        position: "absolute",
        top: 12,
        left: 12,
        right: 12,
        pointerEvents: "none",
        color: "#fff",
        fontFamily: "system-ui, sans-serif",
        textAlign: "left",
      }}>
        <div style={{ fontSize: 15, fontWeight: 600 }}>
          <span style={{ color: "rgba(255,255,255,0.55)", marginRight: 6 }}>{label}</span>
          {title}
        </div>
        <div style={{ fontSize: 12, color: "rgba(255,255,255,0.65)", marginTop: 4, maxWidth: 360, lineHeight: 1.45 }}>{caption}</div>
      </div>
    </section>
  );
}

const STACK_TARGET: Vec3 = [CHAIN_CENTER.x, CHAIN_CENTER.y, CHAIN_CENTER.z + 14];
const GLYPH_TARGET: Vec3 = [CHAIN_CENTER.x, CHAIN_CENTER.y, CHAIN_CENTER.z];

export default function GlyphEvolutionDemo() {
  const [viewSync] = useState(createViewSync);

  return (
    <div style={{ width: "100vw", height: "100vh", display: "flex", flexDirection: "column", background: BACKGROUND, fontFamily: "system-ui, sans-serif" }}>
      <header style={{
        display: "flex",
        flexWrap: "wrap",
        alignItems: "center",
        gap: 16,
        padding: "10px 16px",
        borderBottom: "1px solid rgba(100, 116, 139, 0.3)",
        background: "rgba(15, 23, 42, 0.95)",
        color: "#fff",
        fontSize: 13,
      }}>
        <span style={{ fontSize: 16, fontWeight: 600 }}>Glyph Evolution</span>
        <span style={{ color: "rgba(255,255,255,0.6)" }}>{TRACK_VALUES.length} beads × {NUM_TRACKS} tracks, simulated</span>
        <span style={{ display: "flex", flexWrap: "wrap", gap: 12, marginLeft: "auto" }}>
          {TRACK_NAMES.map((name, i) => (
            <span key={name} style={{ display: "flex", alignItems: "center", gap: 6 }}>
              <span style={{ width: 12, height: 12, borderRadius: 2, background: TRACK_COLORS[i] }} />
              {name}
            </span>
          ))}
        </span>
      </header>

      <main style={{
        flex: 1,
        minHeight: 0,
        display: "grid",
        gridTemplateColumns: "repeat(auto-fit, minmax(320px, 1fr))",
        gridAutoRows: "minmax(360px, 1fr)",
        overflowY: "auto",
      }}>
        <GlyphPanel
          label="(a)"
          title="Stacked area chart"
          caption="Each layer is one track, stacked above the chain and interpolated continuously between beads."
          target={STACK_TARGET}
          sync={viewSync}
        >
          <Chain />
          <StackedArea />
        </GlyphPanel>
        <GlyphPanel
          label="(b)"
          title="Radial glyph"
          caption="Track i gets the angle θ = i/3 · 2π around each bead; ribbons join bead to bead and break at every bead."
          target={GLYPH_TARGET}
          sync={viewSync}
        >
          <Chain />
          <Ribbons buildQuads={segmentedRibbonQuads} />
        </GlyphPanel>
        <GlyphPanel
          label="(c)"
          title="Continuous radial ribbon"
          caption="One smooth curve per track through all beads; the stretch over each bead is filled in (lighter), so every band is unbroken."
          target={GLYPH_TARGET}
          sync={viewSync}
        >
          <Chain />
          <Ribbons buildQuads={continuousRibbonQuads} />
        </GlyphPanel>
      </main>
    </div>
  );
}
