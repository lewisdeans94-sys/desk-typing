// Plane-to-plane mapping (homography) between the camera image and the keyboard drawn on the desk.

export interface Pt {
  x: number;
  y: number;
}

/** 3×3 matrix in row order, with the last entry fixed at 1. */
export type Homography = readonly [number, number, number, number, number, number, number, number, number];

/** Solve A·x = b by Gaussian elimination with partial pivoting. Returns null if singular. */
function solve(a: number[][], b: number[]): number[] | null {
  const n = b.length;
  const m = a.map((row, i) => [...row, b[i]!]);
  for (let col = 0; col < n; col++) {
    let pivot = col;
    for (let r = col + 1; r < n; r++) {
      if (Math.abs(m[r]![col]!) > Math.abs(m[pivot]![col]!)) pivot = r;
    }
    if (Math.abs(m[pivot]![col]!) < 1e-12) return null;
    [m[col], m[pivot]] = [m[pivot]!, m[col]!];
    for (let r = 0; r < n; r++) {
      if (r === col) continue;
      const f = m[r]![col]! / m[col]![col]!;
      for (let c = col; c <= n; c++) m[r]![c]! -= f * m[col]![c]!;
    }
  }
  return m.map((row, i) => row[n]! / row[i]!);
}

/** The homography taking each of four `from` points to the matching `to` point. */
export function homographyFrom(from: readonly Pt[], to: readonly Pt[]): Homography | null {
  if (from.length !== 4 || to.length !== 4) return null;
  const a: number[][] = [];
  const b: number[] = [];
  for (let i = 0; i < 4; i++) {
    const { x, y } = from[i]!;
    const { x: u, y: v } = to[i]!;
    a.push([x, y, 1, 0, 0, 0, -u * x, -u * y]);
    b.push(u);
    a.push([0, 0, 0, x, y, 1, -v * x, -v * y]);
    b.push(v);
  }
  const h = solve(a, b);
  if (!h) return null;
  return [h[0]!, h[1]!, h[2]!, h[3]!, h[4]!, h[5]!, h[6]!, h[7]!, 1];
}

export function applyHomography(h: Homography, p: Pt): Pt {
  const w = h[6] * p.x + h[7] * p.y + h[8];
  return {
    x: (h[0] * p.x + h[1] * p.y + h[2]) / w,
    y: (h[3] * p.x + h[4] * p.y + h[5]) / w,
  };
}

export function dist(a: Pt, b: Pt): number {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

// ---------- Camera pose from the keyboard's outline ----------
//
// From a low camera a fingertip does not line up with the key it touches: the tracked point is
// the middle of the fingertip, a few millimetres above the desk, and from a shallow angle those
// millimetres slide it a whole key row away. Knowing where the camera is lets us ask instead
// "where on a plane that far above the desk is this point?", which lands on the right key.

type Vec3 = [number, number, number];

export interface PlaneCamera {
  /** Focal length in pixels; the optical centre is taken to be the middle of the picture. */
  f: number;
  cx: number;
  cy: number;
  /** Plane axes and origin in camera space: a plane point (X, Y, Z) sits at r1·X + r2·Y + r3·Z + t. */
  r1: Vec3;
  r2: Vec3;
  r3: Vec3;
  t: Vec3;
  /** +1 or −1: which way along r3 is "above the desk" (the camera's side). */
  up: number;
  /** How steeply the camera looks down at the given point of interest, in degrees. */
  elevationDeg: number;
}

const cross = (a: Vec3, b: Vec3): Vec3 => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const dot = (a: Vec3, b: Vec3): number => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const scale = (a: Vec3, s: number): Vec3 => [a[0] * s, a[1] * s, a[2] * s];

/**
 * Recover the camera from a homography that takes plane units to picture pixels.
 * `centre` is the plane point the elevation is measured at (the middle of the keyboard).
 * The focal length is measured from the outline's perspective. When that fails (a square-on view,
 * or an outline dragged too roughly to be a true rectangle) `fallbackF` is used instead, and
 * without one the result is null.
 */
export function cameraFromHomography(
  toPixels: Homography,
  width: number,
  height: number,
  centre: Pt,
  fallbackF?: number,
): PlaneCamera | null {
  const cx = width / 2;
  const cy = height / 2;
  // Columns of the homography, with pixel coordinates measured from the picture centre.
  const col = (i: number): Vec3 => {
    const z = toPixels[6 + i]!;
    return [toPixels[i]! - cx * z, toPixels[3 + i]! - cy * z, z];
  };
  const h1 = col(0);
  const h2 = col(1);
  const h3 = col(2);

  // The two plane axes are at right angles and equally long. Each fact gives one equation
  // a/f² + b = 0; solve both together for 1/f².
  const a1 = h1[0] * h2[0] + h1[1] * h2[1];
  const b1 = h1[2] * h2[2];
  const a2 = h1[0] ** 2 + h1[1] ** 2 - h2[0] ** 2 - h2[1] ** 2;
  const b2 = h1[2] ** 2 - h2[2] ** 2;
  const invF2 = -(a1 * b1 + a2 * b2) / (a1 * a1 + a2 * a2);
  const longSide = Math.max(width, height);
  let f = invF2 > 0 ? Math.sqrt(1 / invF2) : NaN;
  // Real phone and laptop cameras fall well inside this range; anything else is a bad outline.
  if (!(f > 0.4 * longSide && f < 2.5 * longSide)) {
    if (!fallbackF) return null;
    f = fallbackF;
  }

  const unK = (h: Vec3): Vec3 => [h[0] / f, h[1] / f, h[2]];
  const k1 = unK(h1);
  const k2 = unK(h2);
  const k3 = unK(h3);
  let lambda = (Math.hypot(...k1) + Math.hypot(...k2)) / 2;
  if (k3[2] < 0) lambda = -lambda; // the keyboard is in front of the camera
  const r1 = scale(k1, 1 / lambda);
  const r2 = scale(k2, 1 / lambda);
  const t = scale(k3, 1 / lambda);
  const r3 = cross(r1, r2);

  // Camera position in plane coordinates is −Rᵀ·t.
  const camX = -dot(r1, t);
  const camY = -dot(r2, t);
  const camZ = -dot(r3, t);
  const ground = Math.hypot(camX - centre.x, camY - centre.y);
  return {
    f, cx, cy, r1, r2, r3, t,
    up: camZ >= 0 ? 1 : -1,
    elevationDeg: (Math.atan2(Math.abs(camZ), ground) * 180) / Math.PI,
  };
}

/** Where a picture point (pixels) lies on the plane `heightAbove` units above the desk. */
export function imageToPlane(cam: PlaneCamera, p: Pt, heightAbove: number): Pt | null {
  const d: Vec3 = [(p.x - cam.cx) / cam.f, (p.y - cam.cy) / cam.f, 1];
  const z = cam.up * heightAbove;
  const rhs = [0, 1, 2].map((i) => -(cam.r3[i]! * z + cam.t[i]!));
  const m = [0, 1, 2].map((i) => [cam.r1[i]!, cam.r2[i]!, -d[i]!]);
  const s = solve(m, rhs);
  return s ? { x: s[0]!, y: s[1]! } : null;
}

/** Where a plane point at a height shows up in the picture (pixels). */
export function planeToImage(cam: PlaneCamera, p: Pt, heightAbove = 0): Pt {
  const z = cam.up * heightAbove;
  const c = [0, 1, 2].map((i) => cam.r1[i]! * p.x + cam.r2[i]! * p.y + cam.r3[i]! * z + cam.t[i]!);
  return { x: (cam.f * c[0]!) / c[2]! + cam.cx, y: (cam.f * c[1]!) / c[2]! + cam.cy };
}
