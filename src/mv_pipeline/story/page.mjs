// Shared by the storyboard and lyric review pages: undo, unfinished edits kept in this browser, and playback.

// States are compared as JSON. Steps with the same group (one text field) become one undo step.
export function history(initial, limit = 200) {
  const past = [], future = [];
  let now = JSON.stringify(initial), open = null;
  const step = (from, to) => {
    if (!from.length) return null;
    to.push(now);
    now = from.pop();
    open = null;
    return JSON.parse(now);
  };
  return {
    record(state, group = null) {
      const next = JSON.stringify(state);
      if (next === now) return false;
      if (group === null || group !== open) past.push(now);
      if (past.length > limit) past.shift();
      future.length = 0;
      now = next;
      open = group;
      // Typing that ends where it began leaves nothing to undo.
      if (past.at(-1) === now) {
        past.pop();
        open = null;
      }
      return true;
    },
    undo: () => step(past, future),
    redo: () => step(future, past),
    get now() { return JSON.parse(now); },
    get canUndo() { return past.length > 0; },
    get canRedo() { return future.length > 0; },
  };
}

// The fingerprint of the input is part of the key, so edits never reach another version.
export function shelf(storage, kind, input) {
  const prefix = "orpheus-edit:", key = prefix + kind + ":" + input, limit = 30;
  function others() {
    const found = [];
    for (let i = 0; i < storage.length; i++) {
      const name = storage.key(i);
      if (!name?.startsWith(prefix) || name === key) continue;
      let saved = "";
      try { saved = String(JSON.parse(storage.getItem(name)).saved); } catch { /* treated as the oldest */ }
      found.push({name, saved});
    }
    return found.sort((a, b) => a.saved < b.saved ? -1 : 1);
  }
  return {
    key,
    write(state) {
      const text = JSON.stringify({version: 1, saved: new Date().toISOString(), state});
      const old = others(), gone = [];
      const drop = () => {
        const {name} = old.shift();
        gone.push([name, storage.getItem(name)]);
        storage.removeItem(name);
      };
      for (;;) {
        try {
          storage.setItem(key, text);
          break;
        } catch (error) {
          if (old.length) {
            drop();
            continue;
          }
          // Nothing was gained, so the other edits must stay.
          for (const [name, value] of gone) storage.setItem(name, value);
          throw error;
        }
      }
      while (old.length >= limit) drop();
    },
    read() {
      const text = storage.getItem(key);
      const value = text ? JSON.parse(text) : null;
      return value?.version === 1 ? value : null;
    },
    clear() { storage.removeItem(key); },
  };
}

// adopt() applies a state or throws. empty() tells whether a state equals the input.
export function editing({kind, input, initial, empty, adopt, changed, notice}) {
  const steps = history(initial);
  let store = null, kept = true;
  try { store = shelf(window.localStorage, kind, input); } catch { /* blocked by the browser */ }
  function keep(state) {
    try {
      if (empty(state)) store?.clear();
      else store?.write(state);
      kept = Boolean(store) || empty(state);
    } catch {
      kept = false;
    }
    if (!kept) notice("このブラウザでは編集を自動で残せません。閉じる前に保存してください。", true);
    changed(steps);
  }
  function move(state) {
    if (state === null) return;
    adopt(state);
    keep(state);
  }
  // Two tabs with the same version share one kept entry. The last writer would win without a word.
  window.addEventListener("storage", event => {
    if (!store || event.key !== store.key || event.newValue === event.oldValue) return;
    const mine = steps.now;
    try {
      const other = event.newValue === null ? null : JSON.parse(event.newValue).state;
      if (other === null ? empty(mine) : JSON.stringify(other) === JSON.stringify(mine)) return;
    } catch { /* unreadable, so it differs */ }
    // The browser no longer holds the edits of this tab.
    if (!empty(mine)) kept = false;
    notice("同じ版を開いた別のタブで編集が変わりました。このタブで続けて編集すると、残る編集はこのタブのものに置き換わります。", true);
  });
  window.addEventListener("beforeunload", event => { if (!kept) event.preventDefault(); });
  window.addEventListener("keydown", event => {
    if (!(event.ctrlKey || event.metaKey) || event.altKey || event.isComposing) return;
    // A text field keeps the undo of the browser. Its result is recorded like typing.
    const target = /** @type {Partial<Element>} */ (event.target);
    if (target.matches?.("input:not([type=range]):not([type=file]), textarea")) return;
    const key = event.key.toLowerCase();
    if (key !== "z" && key !== "y") return;
    event.preventDefault();
    move(key === "y" || event.shiftKey ? steps.redo() : steps.undo());
  });
  return {
    record(state, group) { if (steps.record(state, group)) keep(state); },
    undo: () => move(steps.undo()),
    redo: () => move(steps.redo()),
    restore() {
      let saved = null;
      const refuse = () => {
        try { store.clear(); } catch { /* the entry stays, but is not used */ }
        notice("残っていた編集を読めなかったため、使いませんでした。", true);
      };
      try { saved = store?.read(); } catch { refuse(); }
      if (saved && !empty(saved.state)) {
        try {
          adopt(saved.state);
          steps.record(saved.state);
          notice("前回の編集を戻しました（" + new Date(saved.saved).toLocaleString("ja-JP") + "）。「取り消す」で読み込み時に戻せます。");
        } catch {
          adopt(initial);
          refuse();
        }
      }
      changed(steps);
    },
  };
}

export async function fingerprint(file) {
  if (!globalThis.crypto?.subtle) return null;
  try {
    const hash = await crypto.subtle.digest("SHA-256", await file.arrayBuffer());
    return Array.from(new Uint8Array(hash), n => n.toString(16).padStart(2, "0")).join("");
  } catch {
    return null;
  }
}

export function at(spans, frame) {
  return spans.find(span => span.start <= frame && frame < span.end) ?? null;
}

// Seconds inside the clip file for one frame of a cut. The middle of the frame avoids rounding to its neighbour.
// frames is the length of the whole file. A loop keeps one frame after its end, like the timeline.
// The chosen range is used up and its last frame stays: playing on would show frames outside the shot.
export function clipHeld(range, local) {
  return range.mode === "still" || (range.fit !== "loop" && range.start + local * range.step + 1e-6 >= range.end - 1);
}

export function clipTime(range, local, frames) {
  if (range.mode === "still") return (range.start + 0.5) / range.source_fps;
  let position = range.start + local * range.step;
  if (range.fit === "loop") {
    const length = Math.min(range.end, frames - 1) - range.start - (range.crossfade_frames ?? 0);
    position = range.start + (position - range.start) % length;
  }
  return (Math.floor(Math.min(position, range.end - 1) + 1e-6) + 0.5) / range.source_fps;
}

// One clock for the page. Without a sound file it runs silently on the timer of the browser.
export function player({audio, button, slider, seconds, tick, failed = () => {}}) {
  let base = 0, started = 0, playing = false, until = Infinity, request = 0, sound = false, turn = 0;
  const clamp = t => Math.min(seconds, Math.max(0, t));
  const now = () => clamp(sound ? audio.currentTime : playing ? base + (performance.now() - started) / 1000 : base);
  function show() {
    const t = now();
    slider.value = String(t);
    button.textContent = playing ? "停止" : "再生";
    tick(t, playing);
  }
  function stop(t = now()) {
    base = clamp(t);
    turn++;
    playing = false;
    until = Infinity;
    cancelAnimationFrame(request);
    if (sound) {
      audio.pause();
      audio.currentTime = base;
    }
    show();
  }
  function loop() {
    if (!playing) return;
    const t = now();
    if (t >= until || t >= seconds || sound && audio.ended) return stop(Math.min(t, until));
    show();
    request = requestAnimationFrame(loop);
  }
  async function play(from = null, to = null) {
    if (from !== null || now() >= seconds) stop(from ?? 0);
    until = to ?? Infinity;
    base = now();
    started = performance.now();
    playing = true;
    const mine = ++turn;
    if (sound) {
      // Stopping rejects the play request before it. That must not stop the one that replaced it.
      try { await audio.play(); } catch { return mine === turn ? stop() : undefined; }
      if (mine !== turn) return;
    }
    cancelAnimationFrame(request);
    loop();
  }
  slider.max = String(seconds);
  slider.step = "0.001";
  slider.addEventListener("input", () => stop(Number(slider.value)));
  button.addEventListener("click", () => playing ? stop() : play());
  // The event of our own pause arrives late, when the next excerpt may already be playing.
  audio.addEventListener("pause", () => { if (playing && sound && audio.paused) stop(); });
  // The bytes can match and still be a format this browser cannot decode.
  audio.addEventListener("error", () => {
    if (!sound) return;
    const t = base;
    sound = false;
    stop(t);
    failed();
  });
  show();
  return {
    play, stop, now,
    get playing() { return playing; },
    use(url) {
      stop();
      if (audio.src) URL.revokeObjectURL(audio.src);
      audio.src = url;
      sound = true;
      audio.currentTime = base;
    },
  };
}
