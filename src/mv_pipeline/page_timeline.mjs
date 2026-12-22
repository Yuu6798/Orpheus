// A zoomable time axis shared by the editors: waveform, bars, and handles that can be dragged.
const NARROWEST = 0.05;

export function fitted(view, limits) {
  const whole = Math.max(NARROWEST, limits.end - limits.start);
  const span = Math.min(whole, Math.max(NARROWEST, view.end - view.start));
  const start = Math.min(limits.start + whole - span, Math.max(limits.start, view.start));
  return {start, end: start + span};
}

export function zoomed(view, factor, at, limits) {
  const span = Math.max(NARROWEST, (view.end - view.start) * factor);
  const ratio = (at - view.start) / (view.end - view.start);
  return fitted({start: at - ratio * span, end: at - ratio * span + span}, limits);
}

export function panned(view, seconds, limits) {
  return fitted({start: view.start + seconds, end: view.end + seconds}, limits);
}

export function nearest(handles, time, tolerance) {
  let found = null;
  for (const handle of handles) {
    const gap = Math.abs(handle.time - time);
    // The later entry wins a tie, so callers list the selected handle last.
    if (gap <= tolerance && (!found || gap <= found.gap)) found = {handle, gap};
  }
  return found?.handle ?? null;
}

export function snapped(time, candidates, tolerance) {
  let best = time, gap = tolerance;
  for (const value of candidates) {
    if (Math.abs(value - time) <= gap) {
      best = value;
      gap = Math.abs(value - time);
    }
  }
  return best;
}

// The furthest usable value on the way from a good one to the pointer.
export function reach(good, wanted, usable) {
  if (usable(wanted)) return wanted;
  let low = good, high = wanted;
  for (let i = 0; i < 24; i++) {
    const middle = (low + high) / 2;
    if (usable(middle)) low = middle;
    else high = middle;
  }
  // Whole milliseconds, on the usable side of the limit.
  return Number((good + Math.trunc((low - good) * 1000) / 1000).toFixed(6));
}

export function peakAt(audio, from, to) {
  const first = Math.max(0, Math.floor(from / audio.interval));
  const last = Math.min(audio.peaks.length, Math.max(first + 1, Math.ceil(to / audio.interval)));
  let peak = 0;
  for (let i = first; i < last; i++) peak = Math.max(peak, audio.peaks[i]);
  return peak;
}

export function tickStep(span, width) {
  const wanted = span * 80 / Math.max(1, width);
  for (const step of [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600]) {
    if (step >= wanted) return step;
  }
  return 1800;
}

function tickLabel(time, step) {
  const digits = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  if (time < 60) return time.toFixed(digits);
  const minutes = Math.floor(time / 60 + 1e-9);
  return minutes + ":" + Math.max(0, time - 60 * minutes).toFixed(digits).padStart(digits ? digits + 3 : 2, "0");
}

// box receives the pointer and the wheel. The page keeps its own keyboard controls.
export function timeline(box, canvas, options) {
  const {audio, limits, marks, cursor, seek, grab, drag, drop} = options;
  let view = fitted(limits(), limits());
  let held = null, hover = null;
  const width = () => Math.max(1, canvas.getBoundingClientRect().width);
  const timeAt = clientX => {
    const area = canvas.getBoundingClientRect();
    return view.start + (clientX - area.left) / Math.max(1, area.width) * (view.end - view.start);
  };
  const slack = pixels => pixels * (view.end - view.start) / width();
  const pick = event => nearest(marks().handles, timeAt(event.clientX), slack(event.pointerType === "touch" ? 18 : 8));

  function draw() {
    const area = canvas.getBoundingClientRect();
    const {width: wide, height: tall} = area;
    if (!wide || !tall) return;
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(wide * scale);
    canvas.height = Math.round(tall * scale);
    const g = canvas.getContext("2d");
    if (!g) return;
    g.scale(scale, scale);
    const span = view.end - view.start;
    const x = t => (t - view.start) * wide / span;
    const middle = tall * 0.5;
    const {bars, pins, handles, region, active} = marks();
    if (region) {
      g.fillStyle = "#73e2d016";
      g.fillRect(x(region.start), 0, Math.max(1, x(region.end) - x(region.start)), tall);
    }
    g.font = "10px system-ui, sans-serif";
    const step = tickStep(span, wide);
    for (let i = Math.ceil(view.start / step - 1e-9); i * step <= view.end; i++) {
      g.fillStyle = "#2a3a4b";
      g.fillRect(x(i * step), 0, 1, tall);
      g.fillStyle = "#8ba0b4";
      g.fillText(tickLabel(i * step, step), x(i * step) + 3, tall - 3);
    }
    g.fillStyle = "#405269";
    g.fillRect(0, middle, wide, 1);
    if (audio) {
      g.fillStyle = "#7696af";
      for (let col = 0; col < wide; col += 2) {
        const size = peakAt(audio, view.start + col * span / wide, view.start + (col + 2) * span / wide) / 100 * tall * 0.52;
        g.fillRect(col, middle - size / 2, 1.5, size);
      }
    }
    for (const bar of bars) {
      if (bar.end < view.start || bar.start > view.end) continue;
      const left = x(bar.start), size = Math.max(1, x(bar.end) - left - 1);
      g.globalAlpha = bar.dim ? 0.35 : 1;
      g.fillStyle = bar.tone;
      g.fillRect(left, 4, size, 5);
      if (bar.label && size > 14) {
        g.save();
        g.beginPath();
        g.rect(left, 9, size, 14);
        g.clip();
        g.fillText(bar.label, left + 2, 20);
        g.restore();
      }
      g.globalAlpha = 1;
    }
    for (const pin of pins) {
      if (pin.time < view.start || pin.time > view.end) continue;
      g.globalAlpha = pin.dim ? 0.35 : 1;
      g.fillStyle = pin.tone;
      g.fillRect(x(pin.time) - 1, tall - 34, 3, 16);
      if (pin.label) g.fillText(pin.label, x(pin.time) + 4, tall - 22);
      g.globalAlpha = 1;
    }
    for (const handle of handles) {
      const strong = handle === held?.handle || (hover && handle.key === hover);
      g.fillStyle = handle.tone;
      g.globalAlpha = strong ? 0.9 : 0.25;
      g.fillRect(x(handle.time) - 0.5, 0, 1, tall);
      g.globalAlpha = 1;
      if (strong) g.fillRect(x(handle.time) - 3, middle - 9, 6, 18);
    }
    if (active) {
      g.strokeStyle = active.tone;
      g.setLineDash([4, 3]);
      g.beginPath();
      g.moveTo(x(active.time), 0);
      g.lineTo(x(active.time), tall);
      g.stroke();
      g.setLineDash([]);
    }
    const now = cursor();
    if (now >= view.start && now <= view.end) {
      g.fillStyle = "#ffffff";
      g.fillRect(x(now) - 1, 0, 2, tall);
      g.fillRect(x(now) - 5, 0, 11, 4);
    }
  }

  function show(next) {
    view = fitted(next, limits());
    draw();
  }

  box.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button) return;
    const handle = pick(event);
    if (handle && grab(handle)) {
      held = {handle, moved: false, from: event.clientX, offset: handle.time - timeAt(event.clientX), good: handle.time};
    } else {
      held = {handle: null};
      seek(timeAt(event.clientX));
    }
    // The pointer can already be gone, for example after a synthetic event.
    try { box.setPointerCapture(event.pointerId); } catch { /* keep the drag without the capture */ }
    draw();
  });
  box.addEventListener("pointermove", event => {
    if (!held) {
      const found = pick(event);
      box.style.cursor = found ? "ew-resize" : "pointer";
      if ((found?.key ?? null) !== hover) {
        hover = found?.key ?? null;
        draw();
      }
      return;
    }
    if (!held.handle) {
      seek(timeAt(event.clientX));
      return;
    }
    if (!held.moved && Math.abs(event.clientX - held.from) < 3) return;
    held.moved = true;
    let wanted = timeAt(event.clientX) + held.offset;
    if (!event.altKey) wanted = snapped(wanted, [cursor(), ...(marks().snaps ?? [])], slack(6));
    held.good = drag(held.handle, Number(wanted.toFixed(3)), held.good);
    draw();
  });
  function finish(event, keep) {
    if (!held) return;
    const {handle, moved} = held;
    held = null;
    if (handle) drop(handle, keep && moved);
    draw();
  }
  box.addEventListener("pointerup", event => finish(event, true));
  box.addEventListener("pointercancel", event => finish(event, false));
  box.addEventListener("pointerleave", () => { if (hover) { hover = null; draw(); } });
  box.addEventListener("wheel", event => {
    // A plain wheel still scrolls the page.
    if (event.ctrlKey || event.metaKey) {
      event.preventDefault();
      show(zoomed(view, Math.exp(Math.max(-60, Math.min(60, event.deltaY)) / 120), timeAt(event.clientX), limits()));
    } else if (event.shiftKey || Math.abs(event.deltaX) > Math.abs(event.deltaY)) {
      event.preventDefault();
      show(panned(view, slack(event.deltaX || event.deltaY), limits()));
    }
  }, {passive: false});
  window.addEventListener("resize", draw);

  return {
    draw, show,
    get view() { return view; },
    get busy() { return Boolean(held?.handle); },
    zoom(factor) {
      const now = cursor();
      const at = now >= view.start && now <= view.end ? now : (view.start + view.end) / 2;
      show(zoomed(view, factor, at, limits()));
    },
    // Follow playback a page at a time instead of moving the picture on every frame.
    follow(time) {
      const span = view.end - view.start;
      if (!held && (time < view.start || time > view.end)) show({start: time - span * 0.1, end: time + span * 0.9});
      else draw();
    },
  };
}
