// Shared by the self-contained review page and the Node regression tests.
export const frame = (time, fps) => Math.floor(time * fps + 1e-9);

export function clock(time, precise = false) {
  if (!Number.isFinite(time) || time < 0) return "––:––";
  const unit = precise ? 1000 : 100;
  const ticks = Math.round(time * unit);
  return String(Math.floor(ticks / (60 * unit))).padStart(2, "0") + ":" +
    String(Math.floor(ticks / unit) % 60).padStart(2, "0") + "." +
    String(ticks % unit).padStart(precise ? 3 : 2, "0");
}

export function problems(rows, fps, duration) {
  return rows.map((row, i) => {
    const {text, start_s: start, end_s: end} = row;
    const next = rows[i + 1];
    if (!text.trim() || /[\r\n]/.test(text)) return "本文を1行入力してください";
    if (text.includes("-->")) return "本文から --> を取り除いてください";
    if ([...text.trim()].length > 180) return "文字数を減らしてください";
    if (!Number.isFinite(start) || !Number.isFinite(end)) return "開始と終了を秒で入力してください";
    if (start < 0 || end > duration + 1e-6) return "曲の範囲に収めてください";
    if (start >= end) return "終了を開始より遅くしてください";
    if (next && Number.isFinite(next.start_s)) {
      if (end > next.start_s + 1e-6) return "次の行と重なっています";
      if (frame(next.start_s, fps) - frame(start, fps) < 2) return "次の行までに表示と空白の2コマが必要です";
    }
    return "";
  });
}

export function advance(time, step, fps, duration, end = false) {
  const n = end ? Math.ceil(time * fps - 1e-9) : frame(time, fps);
  return Math.min(duration, Math.max(0, (n + step) / fps));
}

export function atTime(rows, time, fps) {
  const n = frame(time, fps);
  return rows.findIndex((r, i) => Number.isFinite(r.start_s) && Number.isFinite(r.end_s) &&
    frame(r.start_s, fps) <= n && n < Math.ceil(r.end_s * fps - 1e-9) &&
    (i + 1 === rows.length || n < frame(rows[i + 1].start_s, fps) - 1));
}

export function saveData(data, rows) {
  return {audio_sha256: data.audio_sha256, lyrics: rows.map(row => ({
    id: row.id, text: row.text.trim(), start_s: row.start_s, end_s: row.end_s,
  }))};
}

if (typeof document !== "undefined") {
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("project").textContent);
  const {fps, duration} = data;
  const video = $("video");
  const original = data.lyrics;
  const copy = list => list.map(row => ({...row}));
  let rows = copy(original);
  let selected = 0, playing = -1, loop = false, dirty = false;
  let history = [], future = [];
  const nodes = rows.map((row, i) => {
    const button = document.createElement("button");
    button.className = "cue";
    for (const kind of ["index", "start", "words", "end"]) {
      const cell = document.createElement("span");
      cell.className = kind;
      button.appendChild(cell);
    }
    button.firstChild.textContent = String(i + 1).padStart(2, "0");
    button.onclick = () => select(i, true);
    $("cues").appendChild(button);
    return button;
  });
  const inputs = {text: $("words"), start_s: $("start"), end_s: $("end")};
  const changed = (a, b) => a.start_s !== b.start_s || a.end_s !== b.end_s || a.text !== b.text;
  const save = () => JSON.stringify(saveData(data, rows));
  let saved = save();

  function refreshInputs() {
    const row = rows[selected];
    for (const [k, input] of Object.entries(inputs)) {
      input.value = k === "text" ? row.text : Number.isFinite(row[k]) ? row[k].toFixed(3) : "";
    }
  }

  function render() {
    const errors = problems(rows, fps, duration);
    nodes.forEach((el, i) => {
      const row = rows[i];
      el.classList.toggle("selected", i === selected);
      el.classList.toggle("edited", changed(row, original[i]));
      el.classList.toggle("invalid", !!errors[i]);
      el.setAttribute("aria-pressed", i === selected);
      el.children[1].textContent = clock(row.start_s);
      el.children[2].textContent = row.text || "（空の行）";
      el.children[3].textContent = clock(row.end_s);
      el.title = errors[i] || row.text;
    });
    const bad = errors.findIndex(Boolean);
    const index = errors[selected] ? selected : bad;
    $("message").classList.toggle("error", bad >= 0);
    const edited = rows.filter((r, i) => changed(r, original[i])).length;
    $("message").textContent = bad >= 0 ? (index + 1) + "行目  " + errors[index] :
      edited ? edited + "行を変更。動画内の文字は再出力時に更新されます。" : "動画内の文字は再出力時に更新されます。";
    $("total").textContent = rows.length + "行";
    $("current").textContent = String(selected + 1).padStart(2, "0") + " / " + String(rows.length).padStart(2, "0");
    $("save").disabled = bad >= 0;
    $("undo").disabled = !history.length;
    $("redo").disabled = !future.length;
    $("before").disabled = !selected;
    $("next").disabled = selected === rows.length - 1;
    $("loop").disabled = !!errors[selected];
    if (errors[selected]) setLoop(false);
    const row = rows[selected];
    const start = Math.max(0, Math.min(1, row.start_s / duration));
    const end = Math.max(start, Math.min(1, row.end_s / duration));
    $("region").style.left = (100 * start) + "%";
    $("region").style.width = (100 * (end - start)) + "%";
    dirty = saved !== save();
    update();
  }

  function snapshot() {
    history.push({rows: copy(rows), selected});
    if (history.length > 100) history.shift();
    future = [];
  }

  function restore(source, dest) {
    if (!source.length) return;
    dest.push({rows: copy(rows), selected});
    const change = source.pop();
    rows = copy(change.rows);
    select(change.selected, false);
  }

  function select(i, seek) {
    if (i < 0 || i >= rows.length) return;
    selected = i;
    refreshInputs();
    if (seek && Number.isFinite(rows[i].start_s)) video.currentTime = Math.max(0, Math.min(duration, rows[i].start_s));
    render();
    const container = $("cues");
    const y = nodes[i].offsetTop - container.scrollTop;
    if (y < 0 || y + nodes[i].offsetHeight > container.clientHeight) {
      container.scrollTop = nodes[i].offsetTop - (container.clientHeight - nodes[i].offsetHeight) / 2;
    }
  }

  function setLoop(enable) {
    loop = enable;
    $("loop").setAttribute("aria-pressed", loop);
  }

  function update() {
    const time = video.currentTime;
    $("seek").value = time;
    $("seek").setAttribute("aria-valuetext", clock(time, true));
    $("time").textContent = clock(time, true);
    $("playhead").style.left = (100 * Math.min(1, time / duration)) + "%";
    const current = atTime(rows, time, fps);
    if (playing !== current) {
      nodes[playing]?.classList.remove("active");
      nodes[current]?.classList.add("active");
      playing = current;
    }
    $("live").textContent = current < 0 ? "—" : rows[current].text;
  }

  function commit(field, value) {
    if (rows[selected][field] === value) return;
    snapshot();
    rows[selected][field] = value;
    refreshInputs();
    render();
  }

  for (const [field, input] of Object.entries(inputs)) {
    let remembered = false;
    input.addEventListener("focus", () => { remembered = false; });
    input.addEventListener("input", () => {
      if (!remembered) { snapshot(); remembered = true; }
      const value = input.valueAsNumber;
      rows[selected][field] = field === "text" ? input.value : Number.isFinite(value) ? value : null;
      render();
    });
  }

  for (const el of document.querySelectorAll("[data-stamp]")) {
    el.onclick = () => {
      const field = el.dataset.stamp;
      const value = el.dataset.step === undefined ? Math.min(video.currentTime, duration) :
        advance(rows[selected][field] ?? video.currentTime, Number(el.dataset.step), fps, duration, field === "end_s");
      commit(field, value);
    };
  }
  $("undo").onclick = () => restore(history, future);
  $("redo").onclick = () => restore(future, history);
  $("before").onclick = () => select(selected - 1, true);
  $("next").onclick = () => select(selected + 1, true);
  $("speed").onchange = () => { video.playbackRate = Number($("speed").value); };
  $("loop").onclick = () => {
    setLoop(!loop);
    if (loop) { video.currentTime = rows[selected].start_s; play(); }
  };
  $("seek").max = duration;
  $("seek").oninput = ev => { setLoop(false); video.currentTime = Number(ev.target.value); update(); };
  $("length").textContent = clock(duration);
  $("fps").textContent = fps + " fps";
  $("state").textContent = data.state;
  $("waveform").setAttribute("d", data.wave.map((v, i) => "M" + (i * 4 + 2) + " " + (24 - v) + "v" + 2 * v).join(""));
  $("wave").setAttribute("viewBox", "0 0 " + (4 * data.wave.length) + " 48");

  $("save").onclick = () => {
    if (problems(rows, fps, duration).some(Boolean)) return;
    const body = save();
    const url = URL.createObjectURL(new Blob([JSON.stringify(JSON.parse(body), null, 2) + "\n"], {type: "application/json"}));
    const a = document.createElement("a");
    a.href = url;
    a.download = "timings.edited.json";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(url), 15000);
    saved = body;
    dirty = false;
    $("message").textContent = "保存先の timings.edited.json を次の --lyrics に指定してください。";
  };

  function play() {
    video.play().catch(() => { $("mediaError").hidden = false; });
  }
  function toggle() { if (video.paused) play(); else video.pause(); }
  $("play").onclick = video.onclick = toggle;
  let animation;
  function step() {
    if (video.paused) return;
    const row = rows[selected];
    if (loop && video.currentTime >= row.end_s) video.currentTime = row.start_s;
    update();
    animation = requestAnimationFrame(step);
  }
  video.onplay = () => {
    $("play").setAttribute("aria-label", "一時停止");
    $("play").classList.add("on");
    cancelAnimationFrame(animation);
    step();
  };
  video.onpause = () => {
    $("play").setAttribute("aria-label", "再生");
    $("play").classList.remove("on");
    cancelAnimationFrame(animation);
    update();
  };
  video.onended = () => {
    if (loop) { video.currentTime = rows[selected].start_s; play(); }
  };
  video.onerror = () => { $("mediaError").hidden = false; };
  video.onloadedmetadata = video.onseeked = update;
  video.src = data.video;
  document.addEventListener("keydown", e => {
    if (e.altKey || e.ctrlKey || e.metaKey || e.target.closest("input,select,textarea")) return;
    if (e.code === "Space" && (!e.target.closest("button") || e.target.closest(".cue"))) { e.preventDefault(); toggle(); }
    if (e.code === "KeyJ") select(selected - 1, true);
    if (e.code === "KeyK") select(selected + 1, true);
    if (e.code === "BracketLeft") commit("start_s", Math.min(duration, video.currentTime));
    if (e.code === "BracketRight") commit("end_s", Math.min(duration, video.currentTime));
  });
  window.addEventListener("beforeunload", e => {
    if (!dirty) return;
    e.preventDefault();
    e.returnValue = true;
  });
  select(0, false);
}
