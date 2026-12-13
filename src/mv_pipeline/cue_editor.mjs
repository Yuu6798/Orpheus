// A phrase can contain one character and several notes. Never zip the two tracks.
function second(value) {
  if (typeof value !== "number" || !Number.isFinite(value) || value < 0 || value > 86400) {
    throw new Error("時刻は 0〜86400 秒の数値で指定してください。");
  }
  return value;
}

function endKey(row) {
  return Object.hasOwn(row, "stop") ? "stop" : "end";
}

function validate(rows) {
  let last = 0;
  for (const [i, row] of rows.entries()) {
    for (const [, start, end] of row.mora ?? []) {
      if (second(start) < last || second(end) <= start) {
        throw new Error((i + 1) + " 行目の音が重なるか、長さがありません。前後の時刻を確認してください。");
      }
      last = end;
    }
    if (!row.glyphs) continue;
    let prior = 0;
    for (const value of row.glyphs) {
      if (second(value) < prior) throw new Error((i + 1) + " 行目の文字の順番が逆になります。");
      prior = value;
    }
    const stop = second(row[endKey(row)]);
    if (stop < prior || !stop) throw new Error((i + 1) + " 行目の文字の時刻が表示終了を越えます。");
  }
  return rows;
}

function point(rows, pick) {
  const {line, kind, index, end} = pick;
  const row = rows[line];
  if (kind === "mora") return [row.mora[index], end ? 2 : 1];
  if (kind === "stop") return [row, endKey(row)];
  return [row.glyphs, index];
}

export function readTime(rows, pick) {
  const [target, key] = point(rows, pick);
  return target[key];
}

export function move(rows, pick, value, link = true) {
  const next = structuredClone(rows);
  const [target, key] = point(next, pick);
  // Only move a shared edge. Leave real intervals of silence intact.
  if (link && pick.kind === "mora") {
    const notes = next.flatMap(row => row.mora ?? []);
    const neighbour = notes[notes.indexOf(target) + (pick.end ? 1 : -1)];
    const edge = pick.end ? 1 : 2;
    if (neighbour && neighbour[edge] === target[key]) neighbour[edge] = value;
  }
  target[key] = second(value);
  return validate(next);
}

function same(a, b) {
  if (a === b) return true;
  if (a === null || b === null || typeof a !== "object" || typeof b !== "object") return false;
  const keys = Object.keys(a);
  return Array.isArray(a) === Array.isArray(b) && keys.length === Object.keys(b).length &&
    keys.every(key => Object.hasOwn(b, key) && same(a[key], b[key]));
}

// Import only timing changes. Keep the checked text, syllables and style from the original.
export function resume(original, incoming) {
  const wrong = new Error("この台本から保存した JSON を選んでください。行・文字・発音・演出を照合します。");
  if (!Array.isArray(incoming) || incoming.length !== original.length) throw wrong;
  const result = structuredClone(original);
  for (const [i, row] of result.entries()) {
    const source = incoming[i];
    if (!source || typeof source !== "object") throw wrong;
    if (row.glyphs) {
      if (!Array.isArray(source.glyphs) || source.glyphs.length !== row.glyphs.length) throw wrong;
      row.glyphs = source.glyphs.map(second);
      row[endKey(row)] = second(source[endKey(row)]);
    }
    for (const [j, note] of (row.mora ?? []).entries()) {
      const other = source.mora?.[j];
      if (!Array.isArray(other) || other.length !== 3) throw wrong;
      note[1] = second(other[1]);
      note[2] = second(other[2]);
    }
    if (!same(row, source)) throw wrong;
  }
  return validate(result);
}

export function section(row) {
  let start = Infinity, end = 0;
  if (row.glyphs) {
    start = row.glyphs[0];
    end = row[endKey(row)];
  }
  if (row.mora?.length) {
    start = Math.min(start, row.mora[0][1]);
    end = Math.max(end, row.mora.at(-1)[2]);
  }
  return {start: Math.max(0, start - 0.28), end: end + 0.28};
}

export function position(row, time) {
  const notes = row.mora ?? [];
  const voice = notes.findIndex(([, a, b]) => a <= time && time < b);
  let glyph = -1;
  if (row.glyphs && time < row[endKey(row)]) {
    for (const [i, value] of row.glyphs.entries()) {
      if (value > time) break;
      glyph = i;
    }
  }
  return {voice, glyph};
}

export function history(rows, pick) {
  const undo = [], redo = [];
  let current = {rows: validate(rows), pick};
  function remember(stack, state) {
    stack.push(state);
    if (stack.length > 80) stack.shift();
  }
  return {
    get canUndo() { return undo.length > 0; },
    get canRedo() { return redo.length > 0; },
    get state() { return current; },
    select(point) { current = {...current, pick: point}; },
    apply(value) {
      if (same(current.rows, value)) return false;
      validate(value);
      remember(undo, current);
      current = {...current, rows: value};
      redo.length = 0;
      return true;
    },
    back() {
      if (undo.length) {
        remember(redo, current);
        current = undo.pop();
      }
    },
    forward() {
      if (redo.length) {
        remember(undo, current);
        current = redo.pop();
      }
    },
  };
}

// Render only from checked data. No paths or user markup enter executable code.
function mount(data) {
  const el = id => document.getElementById(id);
  const {audio, fps, letters} = data;
  const media = el("audio");
  const song = audio?.duration ?? 0;
  const seek = el("seek");
  const stamp = t => t.toFixed(3) + " 秒";
  const first = line => ({
    line, index: 0, kind: data.rows[line].mora?.length ? "mora" : "glyph", end: false,
  });
  const doc = history(data.rows, first(0));
  const rowInfo = () => doc.state.rows[doc.state.pick.line];
  const lineName = i => (typeof data.rows[i].text === "string" && data.rows[i].text) || data.rows[i].mora.map(note => note[0]).join(" ");
  const time = () => readTime(doc.state.rows, doc.state.pick);
  const dirty = () => el("seconds").value !== String(time());
  let lastSaved = doc.state.rows;
  let bounds, cursor = 0, playing = false, frame = 0, sequence = 0;

  function report(message, error = false) {
    el("status").classList.toggle("problem", error);
    el("status").textContent = message;
  }

  function guard() {
    if (!dirty()) return true;
    report("入力した秒を反映するか、「入力を戻す」を押してください。", true);
    el("seconds").focus();
    return false;
  }

  function draw() {
    const canvas = el("wave");
    const {width, height} = canvas.getBoundingClientRect();
    const scale = window.devicePixelRatio || 1;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    const g = canvas.getContext("2d");
    g.scale(scale, scale);
    const span = bounds.end - bounds.start;
    const x = t => (t - bounds.start) * width / span;
    g.fillStyle = "#405269";
    g.fillRect(0, height * 0.47, width, 1);
    if (audio) {
      g.fillStyle = "#7696af";
      const {interval, peaks} = audio;
      for (let col = 0; col < width; col += 2) {
        const from = Math.floor((bounds.start + col * span / width) / interval);
        const to = Math.min(peaks.length, Math.ceil((bounds.start + (col + 2) * span / width) / interval));
        let peak = 0;
        for (let i = from; i < to; i++) peak = Math.max(peak, peaks[i]);
        const size = peak / 100 * height * 0.55;
        g.fillRect(col, height * 0.47 - size / 2, 1.5, size);
      }
    }
    g.fillStyle = "#73e2d0";
    for (const [, a, b] of rowInfo().mora ?? []) g.fillRect(x(a), 8, Math.max(1, x(b) - x(a) - 2), 6);
    g.fillStyle = "#ffd181";
    for (const t of rowInfo().glyphs ?? []) g.fillRect(x(t) - 1, height - 19, 3, 12);
    if (rowInfo().glyphs) g.fillRect(x(rowInfo()[endKey(rowInfo())]) - 1, height - 20, 2, 14);
    g.strokeStyle = doc.state.pick.kind === "mora" ? "#73e2d0" : "#ffd181";
    g.setLineDash([4, 3]);
    g.beginPath();
    g.moveTo(x(time()), 0);
    g.lineTo(x(time()), height);
    g.stroke();
  }

  function place(t) {
    cursor = Math.min(bounds.end, Math.max(bounds.start, t));
    seek.value = String(cursor);
    seek.setAttribute("aria-valuetext", stamp(cursor));
    el("time").textContent = stamp(cursor);
    el("needle").style.left = (100 * (cursor - bounds.start) / (bounds.end - bounds.start)) + "%";
    const row = rowInfo();
    const {voice, glyph} = position(row, cursor);
    el("voice").textContent = voice < 0 ? "—" : row.mora[voice][0];
    el("glyph").textContent = glyph < 0 ? "—" : letters[doc.state.pick.line].slice(0, glyph + 1).join("");
    for (const [i, chip] of Array.from(el("notes").children).entries()) chip.classList.toggle("now", i === voice);
    for (const [i, chip] of Array.from(el("words").children).entries()) chip.classList.toggle("now", i === glyph);
  }

  function pause() {
    sequence++;
    playing = false;
    media.pause();
    cancelAnimationFrame(frame);
    el("play").textContent = "再生";
  }

  async function play(t) {
    pause();
    if (!audio || bounds.start >= song) return;
    const id = sequence;
    playing = true;
    media.currentTime = t >= Math.min(song, bounds.end) ? bounds.start : t;
    media.playbackRate = Number(el("rate").value);
    el("play").textContent = "一時停止";
    try {
      await media.play();
      if (id !== sequence) return;
      tick();
    } catch {
      if (id !== sequence) return;
      pause();
      report("音声を開けません。edit.html と audio.wav を同じ場所に置いてください。", true);
    }
  }

  function tick() {
    if (!playing) return;
    if (media.ended || media.currentTime >= bounds.end) {
      if (el("loop").checked) {
        play(bounds.start);
        return;
      }
      pause();
    }
    place(media.currentTime);
    if (playing) frame = requestAnimationFrame(tick);
  }

  function chip(group, label, detail, kind, index) {
    const {pick} = doc.state;
    const button = document.createElement("button");
    const selected = kind === pick.kind && index === pick.index;
    button.className = "chip";
    button.append(document.createTextNode(label));
    const text = document.createElement("small");
    text.textContent = detail;
    button.append(text);
    button.setAttribute("aria-pressed", String(selected));
    button.onclick = () => {
      if (!guard()) return;
      select({line: pick.line, kind, index, end: false});
      el(group).children[index].focus({preventScroll: true});
    };
    el(group).append(button);
  }

  function render() {
    const {pick} = doc.state;
    const {kind, index, line, end} = pick;
    const row = rowInfo();
    bounds = section(row);
    seek.min = String(bounds.start);
    seek.max = String(bounds.end);
    el("prev").disabled = line === 0;
    el("next").disabled = line === data.rows.length - 1;
    el("lines").value = String(line);
    el("phrase").textContent = lineName(line);
    el("from").textContent = stamp(bounds.start);
    el("to").textContent = stamp(bounds.end);
    const noSound = bounds.start >= song;
    el("short").hidden = !audio || Math.max(row.mora?.at(-1)?.[2] ?? 0, row.glyphs?.at(-1) ?? 0) <= song;
    el("play").disabled = el("replay").disabled = noSound;
    el("noteGroup").hidden = !row.mora?.length;
    el("wordGroup").hidden = !row.glyphs;
    el("notes").replaceChildren();
    el("words").replaceChildren();
    row.mora?.forEach(([label, start, stop], i) => {
      chip("notes", label, start.toFixed(3) + " – " + stop.toFixed(3), "mora", i);
    });
    row.glyphs?.forEach((v, i) => chip("words", letters[line][i], stamp(v), "glyph", i));
    if (row.glyphs) chip("words", "表示終了", stamp(row[endKey(row)]), "stop", row.glyphs.length);
    el("edges").hidden = el("joinLabel").hidden = kind !== "mora";
    el("start").setAttribute("aria-pressed", String(!end));
    el("end").setAttribute("aria-pressed", String(end));
    el("selected").className = kind === "mora" ? "vo" : "wo";
    el("selected").textContent = kind === "stop" ? "表示終了" : kind === "glyph" ?
      "文字　" + letters[line][index] : "発音　" + row.mora[index][0] + (end ? " の終了" : " の開始");
    el("seconds").value = String(time());
    el("revert").hidden = true;
    el("undo").disabled = !doc.canUndo;
    el("redo").disabled = !doc.canRedo;
    draw();
    place(time());
  }

  function select(pick) {
    pause();
    doc.select(pick);
    render();
    report("");
  }

  function change(value) {
    pause();
    try {
      const {rows, pick} = doc.state;
      const updated = move(rows, pick, value, el("join").checked);
      const ok = doc.apply(updated);
      render();
      report(ok ? "変更しました。台本を保存できます。" : "同じ時刻です。");
    } catch (e) {
      report(e.message, true);
    }
  }

  function line(i) {
    if (guard()) select(first(i));
    else el("lines").value = String(doc.state.pick.line);
  }

  function step(direction) {
    if (guard()) change(Number((time() + direction / fps).toFixed(9)));
  }

  el("fps").textContent = fps + " fps";
  el("transport").hidden = !audio;
  el("noaudio").hidden = Boolean(audio);
  if (audio) media.src = "audio.wav";
  data.rows.forEach((_, i) => el("lines").add(new Option((i + 1) + " / " + data.rows.length + "　" + lineName(i), String(i))));
  el("lines").onchange = e => line(Number(e.target.value));
  el("prev").onclick = () => line(doc.state.pick.line - 1);
  el("next").onclick = () => line(doc.state.pick.line + 1);
  el("start").onclick = () => { if (guard()) select({...doc.state.pick, end: false}); };
  el("end").onclick = () => { if (guard()) select({...doc.state.pick, end: true}); };
  el("undo").onclick = () => {
    if (!guard()) return;
    pause();
    doc.back();
    render();
    report("元に戻しました。");
  };
  el("redo").onclick = () => {
    if (!guard()) return;
    pause();
    doc.forward();
    render();
    report("やり直しました。");
  };
  el("set").onclick = () => change(el("seconds").valueAsNumber);
  el("seconds").oninput = () => { el("revert").hidden = !dirty(); };
  el("revert").onclick = () => {
    el("seconds").value = String(time());
    el("revert").hidden = true;
    report("入力を戻しました。");
  };
  el("seconds").onkeydown = e => {
    if (e.key === "Enter") el("set").click();
    if (e.key === "Escape") el("revert").click();
  };
  el("earlier").onclick = () => step(-1);
  el("later").onclick = () => step(1);
  el("stamp").onclick = () => { if (guard()) change(Number(cursor.toFixed(6))); };
  el("play").onclick = () => playing ? pause() : play(cursor);
  el("replay").onclick = () => play(bounds.start);
  el("rate").onchange = e => { media.playbackRate = Number(e.target.value); };
  seek.oninput = () => {
    pause();
    place(seek.valueAsNumber);
  };
  el("open").onclick = () => { if (guard()) el("file").click(); };
  el("file").onchange = async e => {
    const file = e.target.files[0];
    e.target.value = "";
    if (!file) return;
    pause();
    const before = doc.state;
    try {
      const text = await file.text();
      const rows = resume(data.rows, JSON.parse(text));
      if (doc.state !== before || dirty()) throw new Error("編集中です。もう一度開いてください。");
      doc.apply(rows);
      lastSaved = doc.state.rows;
      render();
      report("保存した時刻を開きました。");
    } catch (e) {
      report(e instanceof SyntaxError ? "JSON を読み取れません。" : e.message, true);
    }
  };
  el("save").onclick = () => {
    if (!guard()) return;
    const text = JSON.stringify(doc.state.rows, null, 2) + "\n";
    const link = document.createElement("a");
    link.href = URL.createObjectURL(new Blob([text], {type: "application/json"}));
    link.download = "cues.edited.json";
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 60000);
    lastSaved = doc.state.rows;
    report("ダウンロード先で台本を確認してください。");
  };
  window.addEventListener("beforeunload", e => {
    if (dirty() || doc.state.rows !== lastSaved) {
      e.preventDefault();
      e.returnValue = true;
    }
  });
  window.addEventListener("resize", draw);
  document.addEventListener("visibilitychange", () => { if (document.hidden) pause(); });
  render();
}

if (typeof document !== "undefined") {
  mount(JSON.parse(document.getElementById("model").textContent));
}
