// Shared by the self-contained review page and the Node regression tests.
import {reach, timeline} from "./page_timeline.mjs";
import {keeper} from "./page_keep.mjs";

export const frame = (time, fps) => Math.floor(time * fps + 1e-9);

export function clock(time, precise = false) {
  if (!Number.isFinite(time) || time < 0) return "––:––";
  const unit = precise ? 1000 : 100;
  const ticks = Math.round(time * unit);
  return String(Math.floor(ticks / (60 * unit))).padStart(2, "0") + ":" +
    String(Math.floor(ticks / unit) % 60).padStart(2, "0") + "." +
    String(ticks % unit).padStart(precise ? 3 : 2, "0");
}

function textProblem(text) {
  if (!text.trim() || /[\n-\r\u001c-\u001e\u0085\u2028\u2029]/.test(text)) return "本文を1行入力してください";
  if (/[\ud800-\udfff]/u.test(text)) return "本文の文字コードを確認してください";
  if (text.includes("-->")) return "本文から --> を取り除いてください";
  if ([...text.trim()].length > 180) return "文字数を減らしてください";
  return "";
}

export function problems(rows, fps, duration) {
  return rows.map((row, i) => {
    const {text, start_s: start, end_s: end} = row;
    const next = rows[i + 1];
    const issue = textProblem(text);
    if (issue) return issue;
    if (!Number.isFinite(start) || !Number.isFinite(end)) return "開始と終了を秒で入力してください";
    if (start < 0 || end > duration + 1e-6) return "曲の範囲に収めてください";
    if (start >= end || frame(start, fps) >= Math.ceil(end * fps - 1e-9)) return "終了を開始より遅くしてください";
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

// The player can truncate to microseconds, putting a seek at 29/24 in frame 28.
// Move only the playback cursor across that boundary. Leave stored timing alone.
export function seekTime(start, fps, duration) {
  const time = Math.min(duration, Math.max(0, start));
  const truncated = Math.floor(time * 1e6) / 1e6;
  return frame(truncated, fps) < frame(time, fps) ? Math.min(duration, time + 1e-6) : time;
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

// A kept draft can hold an unfinished time. Everything else must belong to this song.
export function draftRows(data, state) {
  const wrong = new Error("残っていた編集は、この歌詞のものではありません。");
  if (state?.audio_sha256 !== data.audio_sha256 || !Array.isArray(state.lyrics) || state.lyrics.length !== data.lyrics.length) throw wrong;
  return state.lyrics.map((row, i) => {
    const {id} = data.lyrics[i];
    const times = [row?.start_s, row?.end_s];
    if (row?.id !== id || typeof row.text !== "string" || !times.every(v => v === null || Number.isFinite(v))) throw wrong;
    return {id, text: row.text, start_s: row.start_s, end_s: row.end_s};
  });
}

// Import editable fields. Never take media paths or review status from a file.
export async function loadTimings(data, source) {
  // Allow complete saved files but skip an accidentally selected video before reading bytes.
  if (source.size > Math.max(2 * 1024 * 1024, 2048 * data.lyrics.length))
    throw new Error("大きすぎるファイルです。保存した時刻表の JSON を選んでください。");
  let text;
  try {
    text = new TextDecoder("utf-8", {fatal: true}).decode(await source.arrayBuffer());
  } catch {
    throw new Error("読み込めません。UTF-8 の JSON を選んでください。");
  }
  let file;
  try {
    file = JSON.parse(text);
  } catch {
    throw new Error("保存した時刻表の JSON を選んでください。");
  }
  if (!file?.audio_sha256 || file.audio_sha256 !== data.audio_sha256)
    throw new Error("音源を照合できません。同じ音源の時刻表を選んでください。");
  if (!Array.isArray(file.lyrics) || file.lyrics.length !== data.lyrics.length)
    throw new Error("歌詞の行数が違います。同じ行数の時刻表を選んでください。");
  const rows = file.lyrics.map((row, i) => {
    const {id} = data.lyrics[i];
    if (!row || row.id !== id) throw new Error((i + 1) + "行目の ID が違います。行の順番を確認してください。");
    if (typeof row.text !== "string") throw new Error((i + 1) + "行目の歌詞を確認してください。");
    return {id, text: row.text, start_s: row.start_s, end_s: row.end_s};
  });
  const errors = problems(rows, data.fps, data.duration);
  const bad = errors.findIndex(Boolean);
  if (bad >= 0) throw new Error((bad + 1) + "行目  " + errors[bad]);
  return rows;
}

// Replay the marks to undo either an onset or an optional stop with a single pop.
// Keep the audio timestamp. The renderer needs one empty frame between lines.
export function tapRows(rows, marks, fps, duration) {
  const captured = [];
  for (const {kind, time} of marks) {
    if (!Number.isFinite(time) || time < 0 || time > duration) throw new Error("曲の中で記録してください");
    const previous = captured.at(-1);
    if (kind === "end") {
      if (!previous || previous.end_s != null) throw new Error("まず歌い出しを記録してください");
      if (time <= previous.start_s) throw new Error("歌い出しより後で表示を終えてください");
      previous.end_s = time;
      continue;
    }
    if (kind !== "start" || captured.length >= rows.length) throw new Error("全行を記録しました");
    if (time >= duration || frame(time, fps) >= Math.ceil(duration * fps - 1e-9))
      throw new Error("曲の終わりより前で記録してください");
    if (previous) {
      if (previous.end_s != null && time < previous.end_s)
        throw new Error("前の行の終了より後で記録してください");
      const boundary = (frame(time, fps) - 1) / fps;
      if (frame(time, fps) - frame(previous.start_s, fps) < 2 || boundary <= previous.start_s)
        throw new Error("前の歌い出しから2コマ以上空けてください");
      previous.end_s = Math.min(previous.end_s ?? boundary, boundary);
    }
    captured.push({...rows[captured.length], start_s: time, end_s: null});
  }
  const open = captured.length > 0 && captured.at(-1).end_s == null;
  const complete = captured.length === rows.length && captured.length > 0;
  if (complete && open) captured.at(-1).end_s = duration;
  return {captured, open, complete};
}

if (typeof document !== "undefined") {
  /** @type {(id: string) => any} The page is checked for its ids in tests/ui/scripts.test.mjs. */
  const $ = id => document.getElementById(id);
  const data = JSON.parse($("project").textContent);
  const {fps, duration} = data;
  const video = $("video");
  const original = data.lyrics;
  const copy = list => list.map(row => ({...row}));
  let rows = copy(original);
  let selected = 0, playing = -1, loop = false, dirty = false;
  let history = [], future = [], session = null;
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
    $("fileStatus").hidden = true;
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
    $("openTimings").disabled = $("tapOpen").disabled || !!session;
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
    if (keep && remembered !== save()) {
      remembered = save();
      keep.touch();
    }
    update();
  }

  // The close-up of the chosen line. Its two edges can be dragged on the waveform.
  let base = null, keep = null, remembered = save();
  const limits = () => ({start: 0, end: duration});
  const detail = timeline($("detail"), $("detailWave"), {
    audio: data.peaks, limits, cursor: () => video.currentTime,
    marks() {
      const row = rows[selected];
      const bars = rows.flatMap((each, i) => Number.isFinite(each.start_s) && Number.isFinite(each.end_s) ?
        [{start: each.start_s, end: each.end_s, label: each.text, tone: "#8ee1cf", dim: i !== selected}] : []);
      const handles = [["end_s", row.end_s], ["start_s", row.start_s]].flatMap(([key, time]) =>
        Number.isFinite(time) ? [{key, time, tone: "#ffd782"}] : []);
      return {bars, pins: [], handles, snaps: [rows[selected - 1]?.end_s, rows[selected + 1]?.start_s].filter(Number.isFinite),
        region: handles.length === 2 ? {start: row.start_s, end: row.end_s} : null, active: null};
    },
    seek(time) {
      setLoop(false);
      video.currentTime = Math.min(duration, Math.max(0, time));
    },
    grab() {
      if (session) return false;
      video.pause();
      base = {rows: copy(rows), broken: Boolean(problems(rows, fps, duration)[selected])};
      return true;
    },
    drag(handle, wanted, good) {
      const attempt = value => base.rows.map((row, i) => i === selected ? {...row, [handle.key]: value} : {...row});
      const usable = value => {
        const errors = problems(attempt(value), fps, duration);
        return base.broken || (!errors[selected] && !errors[selected - 1]);
      };
      const value = Number(reach(good, Math.min(duration, Math.max(0, wanted)), usable).toFixed(6));
      if (!usable(value)) return good;
      rows = attempt(value);
      refreshInputs();
      render();
      return value;
    },
    drop(handle, moved) {
      const before = base.rows;
      base = null;
      if (moved && changed(rows[selected], before[selected])) {
        history.push({rows: before, selected});
        if (history.length > 100) history.shift();
        future = [];
      } else {
        rows = before;
      }
      refreshInputs();
      render();
    },
  });

  function closeUp() {
    const {start_s: start, end_s: end} = rows[selected];
    if (!Number.isFinite(start) || !Number.isFinite(end)) return;
    const room = Math.max(0.6, (end - start) * 0.35);
    detail.show({start: start - room, end: end + room});
    keep?.where(start - 0.5, Math.min(duration, end + 0.5));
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
    if (session || i < 0 || i >= rows.length) return;
    selected = i;
    refreshInputs();
    closeUp();
    if (seek && Number.isFinite(rows[i].start_s)) video.currentTime = seekTime(rows[i].start_s, fps, duration);
    render();
    follow(i);
  }

  function follow(i) {
    const container = $("cues");
    const y = nodes[i].offsetTop - container.scrollTop;
    if (y < 0 || y + nodes[i].offsetHeight > container.clientHeight) {
      container.scrollTop = nodes[i].offsetTop - (container.clientHeight - nodes[i].offsetHeight) / 2;
    }
  }

  function setLoop(enable) {
    loop = enable;
    $("loop").setAttribute("aria-pressed", String(loop));
  }

  function update() {
    const time = video.currentTime;
    $("seek").value = time;
    $("seek").setAttribute("aria-valuetext", clock(time, true));
    $("time").textContent = clock(time, true);
    $("playhead").style.left = (100 * Math.min(1, time / duration)) + "%";
    const current = atTime(session?.display ?? rows, time, fps);
    if (playing !== current) {
      nodes[playing]?.classList.remove("active");
      nodes[current]?.classList.add("active");
      playing = current;
    }
    $("live").textContent = current < 0 ? "—" : rows[current].text;
    if (!session) detail.follow(time);
  }

  function feedback(message, error = false) {
    $("tapMessage").textContent = message;
    $("tapMessage").classList.toggle("error", error);
  }

  function showMarks(marks) {
    let take;
    try {
      take = tapRows(rows, marks, fps, duration);
    } catch (error) {
      feedback(error.message, true);
      return;
    }
    const {captured, open, complete} = take;
    const count = captured.length;
    const next = Math.min(count, rows.length - 1);
    const errors = complete ? problems(captured, fps, duration) : [];
    const bad = errors.findIndex(Boolean);
    session = {marks, ...take, display: captured.map(r => ({...r, end_s: r.end_s ?? duration}))};
    $("tapCount").textContent = count + " / " + rows.length + " 行";
    $("tapTitle").textContent = complete ? "全行を記録しました" : "この行でタップ　" + (next + 1) + " / " + rows.length;
    $("tapFollowing").textContent = rows[next + 1] ? "次　" + rows[next + 1].text : "最後の行";
    $("takeProgress").style.width = (100 * count / rows.length) + "%";
    $("tapWords").textContent = rows[next].text;
    $("tapTarget").scrollTop = 0;
    $("tapStart").disabled = complete;
    $("tapEnd").disabled = !open;
    $("tapUndo").disabled = !marks.length;
    $("tapApply").disabled = !complete || bad >= 0;
    nodes.forEach((node, i) => {
      const row = captured[i];
      node.classList.toggle("selected", i === next && !complete);
      node.classList.toggle("edited", !!row);
      node.classList.remove("invalid");
      node.children[1].textContent = row ? clock(row.start_s) : "—";
      node.children[3].textContent = row?.end_s == null ? "—" : clock(row.end_s);
    });
    follow(next);
    const latest = marks.at(-1);
    if (bad >= 0) feedback((bad + 1) + "行目  " + errors[bad], true);
    else if (complete) feedback(open ? "最後は曲の終わりまで表示します。早く消すには「表示終了」を押します。" :
      "全行を記録しました。「全行を反映」で編集に戻ります。");
    else if (!latest) feedback("再生し、各行の歌い出しで押します。間奏の前には「表示終了」を押せます。");
    else feedback(clock(latest.time, true) + (open ? "  開始。次の歌い出しで自動的に切り替わります。" :
      "  終了。次の歌い出しまで文字を消します。"));
    update();
  }

  function stamp(kind, position = video.currentTime) {
    if (!session) return;
    if (video.readyState < 1 || video.error || video.seeking) {
      feedback("再生位置が決まってから押してください。", true);
      return;
    }
    showMarks([...session.marks, {kind, time: Math.min(position, duration)}]);
  }

  function finishTake(apply) {
    if (!session) return;
    if (apply && (!session.complete || problems(session.captured, fps, duration).some(Boolean))) return;
    if (!apply && session.marks.length && !window.confirm("今回のタップ入力を破棄しますか？")) return;
    video.pause();
    if (apply && session.captured.some((row, i) => changed(row, rows[i]))) {
      snapshot();
      rows = session.captured;
    }
    session = null;
    document.body.classList.remove("taking");
    $("liveTitle").textContent = "編集中の歌詞";
    $("cues").removeAttribute("inert");
    $("tapPanel").hidden = true;
    $("editPanel").hidden = false;
    select(apply ? 0 : selected, false);
    if (apply) $("message").textContent = "時刻を反映しました。再生して確認後に「時刻表を保存」を押してください。";
    $("play").focus({preventScroll: true});
  }

  $("tapOpen").onclick = () => {
    if (session) return;
    const invalid = rows.findIndex(row => textProblem(row.text));
    if (invalid >= 0) {
      select(invalid, false);
      $("words").focus();
      return;
    }
    video.pause();
    setLoop(false);
    video.currentTime = 0;
    $("fileStatus").hidden = true;
    document.body.classList.add("taking");
    $("liveTitle").textContent = "記録中の歌詞";
    $("cues").setAttribute("inert", "");
    $("editPanel").hidden = true;
    $("tapPanel").hidden = false;
    for (const id of ["undo", "redo", "save", "loop", "openTimings"]) $(id).disabled = true;
    showMarks([]);
    $("tapStart").focus({preventScroll: true});
  };
  $("tapTarget").onclick = () => { if (session && window.getSelection()?.isCollapsed !== false) toggle(); };
  // Record the press, but commit only on click, so dragging off or cancelling adds no mark.
  for (const [button, kind] of [[$("tapStart"), "start"], [$("tapEnd"), "end"]]) {
    let pressed;
    button.onpointerdown = e => {
      pressed = e.isPrimary && !e.button && !video.seeking ? {session, time: video.currentTime} : null;
    };
    button.onpointercancel = () => { pressed = null; };
    button.onclick = e => {
      const start = pressed;
      pressed = null;
      if (e.detail && start) {
        if (start.session === session) stamp(kind, start.time);
      } else {
        stamp(kind);
      }
    };
  }
  $("tapUndo").onclick = () => { if (session) showMarks(session.marks.slice(0, -1)); };
  $("tapDrop").onclick = () => finishTake(false);
  $("tapApply").onclick = () => finishTake(true);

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

  for (const el of /** @type {NodeListOf<HTMLElement>} */ (document.querySelectorAll("[data-stamp]"))) {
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
    if (loop) { video.currentTime = seekTime(rows[selected].start_s, fps, duration); play(); }
  };
  $("seek").max = duration;
  $("seek").oninput = ev => { setLoop(false); video.currentTime = Number(ev.target.value); update(); };
  $("length").textContent = clock(duration);
  $("fps").textContent = fps + " fps";
  $("state").textContent = data.state;
  $("waveform").setAttribute("d", data.wave.map((v, i) => "M" + (i * 4 + 2) + " " + (24 - v) + "v" + 2 * v).join(""));
  $("wave").setAttribute("viewBox", "0 0 " + (4 * data.wave.length) + " 48");

  function notice(message, error = false) {
    const el = $("fileStatus");
    el.classList.toggle("error", error);
    el.textContent = message;
    el.hidden = false;
  }

  $("openTimings").onclick = () => {
    if (!session) $("timingFile").click();
  };
  $("timingFile").onchange = async event => {
    const file = event.target.files[0];
    event.target.value = "";
    if (!file || session || $("openTimings").disabled) return;
    $("openTimings").disabled = $("tapOpen").disabled = true;
    let incoming;
    try {
      incoming = await loadTimings(data, file);
    } catch (error) {
      notice(error.message, true);
      return;
    } finally {
      $("tapOpen").disabled = false;
      $("openTimings").disabled = !!session;
    }
    if (session) return;
    const first = incoming.findIndex((row, i) => changed(row, rows[i]));
    if (first >= 0 && dirty && !window.confirm("未保存の編集があります。時刻表を読み込みますか？ 元に戻すこともできます。")) return;
    video.pause();
    setLoop(false);
    if (first >= 0) snapshot();
    rows = incoming;
    saved = save();
    select(first >= 0 ? first : selected, true);
    notice(first >= 0 ? "時刻表を読み込み、最初に変更がある行に移動しました。" : "現在の内容と同じ時刻表です。");
  };

  $("save").onclick = async () => {
    if (session || problems(rows, fps, duration).some(Boolean)) return;
    const body = save();
    const {message, error} = await keep.save("timings.edited.json", JSON.stringify(JSON.parse(body), null, 2) + "\n",
      "保存先の timings.edited.json を次の --lyrics に指定してください。");
    if (!error) {
      saved = body;
      dirty = saved !== save();      // it may have changed while the workbench was saving
    }
    $("message").classList.toggle("error", error);
    $("message").textContent = message;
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
    if (loop && video.currentTime >= row.end_s) video.currentTime = seekTime(row.start_s, fps, duration);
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
    if (loop) { video.currentTime = seekTime(rows[selected].start_s, fps, duration); play(); }
  };
  video.onerror = () => { $("mediaError").hidden = false; };
  video.onloadedmetadata = video.onseeked = update;
  video.src = data.video;
  document.addEventListener("keydown", e => {
    const on = /** @type {Element} */ (e.target);
    if (detail.busy || e.altKey || e.ctrlKey || e.metaKey || on.closest("input,select,textarea")) return;
    if (session) {
      if (["KeyT", "KeyG", "Space"].includes(e.code)) {
        e.preventDefault();
        if (!e.repeat && !e.isComposing) {
          if (e.code === "Space") toggle();
          else stamp(e.code === "KeyT" ? "start" : "end");
        }
      }
      return;
    }
    if (e.code === "Space" && (!on.closest("button") || on.closest(".cue"))) { e.preventDefault(); toggle(); }
    if (e.code === "KeyJ") select(selected - 1, true);
    if (e.code === "KeyK") select(selected + 1, true);
    if (e.code === "BracketLeft") commit("start_s", Math.min(duration, video.currentTime));
    if (e.code === "BracketRight") commit("end_s", Math.min(duration, video.currentTime));
  });
  $("zoomIn").onclick = () => detail.zoom(0.5);
  $("zoomOut").onclick = () => detail.zoom(2);
  $("zoomLine").onclick = closeUp;
  select(0, false);
  keep = keeper({
    kind: "song-review", input: data.input, notice,
    read: () => rows.some((row, i) => changed(row, original[i])) ? {...saveData(data, rows),
      lyrics: rows.map(({id, text, start_s, end_s}) => ({id, text, start_s, end_s}))} : null,
    adopt(state) {
      const incoming = draftRows(data, state);
      if (!incoming.some((row, i) => changed(row, rows[i]))) return false;
      snapshot();
      rows = incoming;
      remembered = save();
      select(selected, false);
      return true;
    },
  });
  window.addEventListener("beforeunload", e => {
    if (keep.safe && !session?.marks.length) return;
    e.preventDefault();
    e.returnValue = true;
  });
  closeUp();
}
