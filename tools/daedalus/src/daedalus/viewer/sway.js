/* Rows for the bones of hair and cloth. The payload carries them once as short turns and places, the track of the body
   leaves them out. A row is a matrix in columns, 16 numbers. */

/** The track with every chain stiff on the bone that carries it. */
function carried(track, stride, count, sway) {
  const n = sway.carrier.length, body = stride - n * 16, out = new Float32Array(stride * count);
  for (let f = 0; f < count; f++) {
    const from = f * body, to = f * stride;
    out.set(track.subarray(from, from + body), to);
    sway.carrier.forEach((bone, i) => out.set(track.subarray(from + bone * 16, from + bone * 16 + 16), to + body + i * 16));
  }
  return out;
}

/** The track with every chain where it was solved. turns: x, y, z, w in 16 bits, places: the head of the bone. */
function solved(track, stride, count, sway, turns, places, rest) {
  const n = sway.carrier.length, out = track.slice();
  for (let f = 0; f < count; f++) for (let i = 0; i < n; i++) {
    const k = f * n + i, o = (f + 1) * stride - (n - i) * 16;
    let [x, y, z, w] = turns.subarray(k * 4, k * 4 + 4);
    const s = 1 / Math.hypot(x, y, z, w); x *= s; y *= s; z *= s; w *= s;
    const r = [1 - 2 * (y * y + z * z), 2 * (x * y + z * w), 2 * (x * z - y * w), 2 * (x * y - z * w), 1 - 2 * (x * x + z * z),
      2 * (y * z + x * w), 2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y)];
    for (let c = 0; c < 3; c++) for (let a = 0; a < 3; a++) out[o + c * 4 + a] = r[c * 3 + a];
    for (let a = 0; a < 3; a++) {
      out[o + 12 + a] = places[k * 3 + a] - r[a] * rest[i * 3] - r[3 + a] * rest[i * 3 + 1] - r[6 + a] * rest[i * 3 + 2];
    }
  }
  return out;
}

/** A posture between the frames of a loop, on a smooth line through four of them. `at` counts in frames. */
function between(track, stride, count, at, out) {
  const i = Math.floor(at), s = at - i;
  const shares = [((2 - s) * s - 1) * s / 2, ((3 * s - 5) * s * s + 2) / 2, ((4 - 3 * s) * s + 1) * s / 2, (s - 1) * s * s / 2];
  out.fill(0);
  shares.forEach((share, k) => {
    const from = (i + k - 1 + count) % count * stride;
    for (let j = 0; j < stride; j++) out[j] += share * track[from + j];
  });
  return out;
}
