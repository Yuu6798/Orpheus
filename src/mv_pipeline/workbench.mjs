// The workbench shell. Pages stay in a sandboxed frame and only exchange messages with it.
const KIND = {
  "cue-editor": "発音と文字の時刻", "song-review": "歌詞の時刻", "story-review": "絵コンテの確認", "story-kanji": "歌詞の表記",
  "terpsichore-comparison": "動きの比較", "terpsichore-viewer": "動きの確認", other: "そのほかの画面",
};
const STATUS = {running: "実行中", stopping: "中止しています", stopped: "中止しました", done: "完了", failed: "失敗"};
const active = job => job?.status === "running" || job?.status === "stopping";

// The key arrives after #, which a browser never sends. Remove it from the address at once.
export function takeKey(location, storage, history) {
  const found = /^#key=([\w-]{20,80})$/.exec(location.hash);
  if (found) {
    storage.setItem("orpheus-key", found[1]);
    history.replaceState(null, "", location.pathname);
  }
  return found?.[1] ?? storage.getItem("orpheus-key") ?? "";
}

// Run work one at a time, in the order it was given. A failure does not stop what comes after it.
export function inTurn() {
  let last = Promise.resolve();
  return work => {
    const done = last.then(work);
    last = done.catch(() => {});
    return done;
  };
}

export function describe(error) {
  const recovery = error?.recovery ?? {};
  const message = error?.message ?? "";
  const fixes = (recovery.required_inputs ?? []).map(item => {
    const where = [item.path, item.field].filter(value => value && !String(item.reason).includes(value));
    return item.reason + (where.length ? "　" + where.join("　") : "");
  });
  return {message, code: error?.code ?? "", log: error?.details?.log ?? null,
    fixes: [...new Set(fixes)].filter(text => text.trim() !== message.trim()),
    steps: (recovery.next_actions ?? []).map(item => item.description)};
}

export function filled(fields, read) {
  const values = {}, missing = [];
  for (const field of fields) {
    const value = read(field);
    if (value === "" || value === false || value === null) {
      if (field.required) missing.push(field.option ?? field.name);
    } else {
      values[field.name] = value;
    }
  }
  return {values, missing};
}

export function clockText(when) {
  const date = new Date(when);
  return Number.isNaN(date.getTime()) ? "" :
    date.toLocaleString(undefined, {month: "numeric", day: "numeric", hour: "2-digit", minute: "2-digit"});
}

function mount() {
  /** @type {(id: string) => any} The page is checked for its ids in tests/ui/scripts.test.mjs. */
  const el = id => document.getElementById(id);
  /** @type {(selector: string) => NodeListOf<HTMLElement>} */
  const all = selector => document.querySelectorAll(selector);
  const key = takeKey(window.location, window.sessionStorage, window.history);
  const node = (tag, text = "", name = "") => {
    const made = document.createElement(tag);
    if (text) made.textContent = text;
    if (name) made.className = name;
    return made;
  };
  // view is the page in the frame. next has been given to the frame, but the person may still stay on view.
  let view = null, next = null, chosen = null, groups = null, previewJob = 0, span = null, number = 0;
  const waiting = new Map();
  const watched = new Map();

  async function call(name, data = {}) {
    let body;
    try {
      const response = await fetch("/api/" + name, {
        method: "POST", headers: {"Content-Type": "application/json", "X-Orpheus-Key": key}, body: JSON.stringify(data),
      });
      body = await response.json();
    } catch {
      throw new Error("ワークベンチの本体につながりません。起動した窓を確かめてください。");
    }
    if (!body.ok) throw new Error(body.error.message);
    return body.result;
  }

  function say(message, bad = false) {
    el("notice").hidden = !message;
    el("notice").classList.toggle("bad", bad);
    el("notice").firstElementChild.textContent = message;
  }

  // Show a refusal where the person is looking. A failed action never stops the page.
  const guarded = work => async event => {
    event?.preventDefault?.();
    try {
      say("");
      await work(event);
    } catch (error) {
      say(error.message, true);
    }
  };

  function tab(name) {
    for (const section of all("main>section")) section.hidden = section.id !== name;
    for (const button of all("nav button")) {
      if (button.dataset.tab === name) button.setAttribute("aria-current", "page");
      else button.removeAttribute("aria-current");
    }
    if (name === "jobs") guarded(listJobs)();
    if (name === "tools" && !groups) guarded(loadCommands)();
  }

  // ---- pages
  async function home() {
    const state = await call("state");
    el("screens").replaceChildren(...state.screens.map(screen => {
      const card = node("button", "", "card");
      card.append(node("small", KIND[screen.kind] ?? KIND.other, "kind"), node("b", screen.title), node("small", screen.path),
        node("small", clockText(screen.modified * 1000)));
      card.onclick = guarded(() => openPage(screen.path));
      return card;
    }));
    el("none").hidden = state.screens.length > 0;
    el("limited").hidden = !state.limited;
    el("features").replaceChildren(...state.features.map(item => {
      const row = node("tr");
      row.append(node("td", item.available ? "使える" : "まだ使えない", item.available ? "" : "soft"), node("td", item.title),
        node("td", item.needs ?? "", "soft"));
      return row;
    }));
  }

  // Ask the page in the frame, and wait for its answer. null when it does not answer.
  function ask(type) {
    const id = ++number;
    el("frame").contentWindow.postMessage({orpheus: "workbench", type, id}, "*");
    return new Promise(resolve => {
      waiting.set(id, resolve);
      setTimeout(() => { waiting.delete(id); resolve(null); }, 10000);
    });
  }

  // Have the page hand over its unfinished edits. True when nothing on it would be lost.
  const settled = async () => !view?.answers || Boolean((await ask("flush"))?.safe);

  async function openPage(path, version = null) {
    const safe = await settled();
    if (!safe && !window.confirm("この画面には、残せていない編集か入力の途中があります。捨てて別の画面を開きますか？")) return false;
    const opened = await call("open", version === null ? {path} : {path, version});
    if (!safe) await ask("leave");
    el("saved").textContent = "";
    next = opened;
    el("frame").src = opened.url;
    tab("desk");
    return true;
  }

  // The frame has really moved to the opened page. Until then the old page keeps its own view, and can still save.
  function arrive() {
    const opened = view = next;
    // Edits and saves of one page reach the server in the order they were made.
    opened.turn = inTurn();
    opened.revision = 0;
    next = span = null;
    previewJob = 0;
    el("pRun").disabled = false;
    el("pStop").hidden = true;
    el("saved").textContent = "";
    el("deskTab").disabled = false;
    el("deskTitle").textContent = KIND[opened.kind] ?? opened.title;
    el("deskPath").textContent = opened.path;
    el("previewForm").hidden = !opened.editable;
    el("cueInputs").hidden = opened.kind !== "cue-editor";
    for (const [id, name] of Object.entries({pBase: "base", pAudio: "audio", pMouth: "mouth", pTrack: "mouth_track", pFont: "font", pFps: "fps"})) {
      el(id).value = opened.defaults[name] ?? "";
    }
    el("pShown").replaceChildren();
    el("pState").textContent = "";
    versions(opened);
  }
  el("frame").onload = () => { if (next) arrive(); };

  function versions({versions: rows, folder}) {
    el("vFolder").textContent = folder ?? "まだありません。編集すると自動で残ります。";
    el("versions").replaceChildren(...rows.map(row => {
      const button = node("button");
      button.append(node("span", row.file), node("small", (row.how === "manual" ? "保存" : "自動") + "　" + clockText(row.saved), "soft"));
      button.onclick = guarded(async () => {
        if (!view.editable) {
          say("保存した場所  " + folder + "/" + row.file);
          return;
        }
        if (await openPage(view.path, row.number)) say(row.file + " の内容を開きました。ここからの編集は新しい版になります。");
      });
      return button;
    }));
  }

  window.addEventListener("message", async event => {
    // Only the page in the frame. Its origin is opaque, so compare the window itself.
    if (event.source !== el("frame").contentWindow || event.data?.orpheus !== "page") return;
    const {type, id, state, name, text, start, end, safe, answers, view: mark = null} = event.data;
    const source = /** @type {Window} */ (event.source);
    const answer = data => source.postMessage({orpheus: "workbench", ...data}, "*");
    if (next && (mark === next.view || (mark === null && type === "ready"))) arrive();
    const current = view;
    if (!current || (mark !== null && mark !== current.view) || (mark === null && next)) {
      if (type !== "edit" && type !== "save") return;
      const message = "画面が切り替わったため、前の画面の内容は保存していません。その画面を開き直してください。";
      say(message, true);
      answer({type: type === "edit" ? "kept" : "saved", id, error: true, message});
    } else if (type === "ready" || type === "here") {
      current.answers = answers === true;
      if (type === "here") return;
      current.edits = true;
      answer({type: "hello", state: current.state});
    } else if (type === "flushed" || type === "left") {
      waiting.get(id)?.({safe: safe === true});
      waiting.delete(id);
    } else if (type === "where" && Number.isFinite(start) && Number.isFinite(end)) {
      const old = span;
      span = {start: Math.max(0, start).toFixed(2), end: end.toFixed(2)};
      // Follow the chosen line until the person types another range.
      if (!old || (el("pStart").value === old.start && el("pEnd").value === old.end)) {
        el("pStart").value = span.start;
        el("pEnd").value = span.end;
      }
    } else if (type === "edit" && current.edits) {
      const revision = ++current.revision;
      const shows = () => current === view && revision === current.revision;
      current.state = state;              // for a reload of the frame
      el("saved").textContent = "保存しています";
      await current.turn(async () => {
        // A newer edit is already waiting, and the page waits only for the answer to that one.
        if (revision < current.revision) return;
        try {
          const result = await call("edit", {view: current.view, state, revision});
          if (shows()) {
            versions(result);
            el("saved").textContent = result.note ? "下書きを残しました（版にするには直す所があります）" : "自動で保存しました";
          }
          answer({type: "kept", id});
        } catch (error) {
          if (shows()) el("saved").textContent = "保存できていません";
          answer({type: "kept", id, error: true, message: error.message});
        }
      });
    } else if (type === "save") await current.turn(async () => {
      try {
        const result = await call("save", {view: current.view, name, text});
        const message = result.version.file + " として残しました。元のファイルは変えていません。";
        if (current === view) {
          versions(result);
          el("saved").textContent = result.version.file;
          if (!current.editable) say(message + "　" + result.folder);
        }
        answer({type: "saved", id, message});
      } catch (error) {
        if (!current.editable) say(error.message, true);
        answer({type: "saved", id, error: true, message: error.message});
      }
    });
  });

  // ---- short preview of what the page shows
  el("previewForm").onsubmit = guarded(async () => {
    const values = {start: el("pStart").value.trim(), end: el("pEnd").value.trim(), font: el("pFont").value.trim()};
    if (view.kind === "cue-editor") {
      Object.assign(values, {base: el("pBase").value.trim(), audio: el("pAudio").value.trim(), mouth: el("pMouth").value.trim(),
        mouth_track: el("pTrack").value.trim(), fps: el("pFps").value.trim()});
      if (!values.base) throw new Error("口と文字を描く前の画像か動画を選んでください。");
    }
    if (!await settled()) throw new Error("保存できていない編集か、反映していない入力があります。画面で直すか反映してから、試写してください。");
    const job = await call("preview", {view: view.view, values});
    previewJob = job.id;
    el("pRun").disabled = true;
    el("pStop").hidden = false;
    el("pShown").replaceChildren();
    watch(job.id);
  });
  el("pStop").onclick = guarded(() => call("stop", {id: previewJob}));

  function shown(output, autoplay = false) {
    if (output.kind === "page") {
      const button = node("button", output.name + " を開く");
      button.onclick = guarded(() => openPage(output.path));
      return button;
    }
    const media = node(output.kind === "image" ? "img" : output.kind);
    media.src = output.url;
    if (output.kind === "image") media.alt = output.name;
    else media.controls = true;
    if (output.kind === "video") {
      media.playsInline = true;
      media.autoplay = autoplay;
    }
    return media;
  }

  // ---- running commands
  function watch(id) {
    if (watched.has(id)) return;
    watched.set(id, {lines: [], count: 0, job: null});
    async function poll() {
      const known = watched.get(id);
      let job;
      try {
        job = await call("job", {id, since: known.count});
      } catch (error) {
        say(error.message, true);
        setTimeout(poll, 3000);
        return;
      }
      const fresh = known.job === null;
      known.lines = [...known.lines, ...job.lines].slice(-300);
      known.count = job.count;
      known.job = job;
      if (id === previewJob) preview(job, known.lines);
      if (!el("jobs").hidden) paint(id);
      if (active(job)) setTimeout(poll, 500);
      else if (!fresh && id !== previewJob) {
        if (job.status === "done") {
          say(job.title + " が終わりました。結果は「処理」にあります。");
          home().catch(() => {});
        } else if (job.status === "failed") {
          say(job.title + " は完了していません。直す所は「処理」にあります。", true);
        }
      }
      const running = [...watched.values()].filter(item => active(item.job)).length;
      el("running").textContent = running ? String(running) : "";
    }
    poll();
  }

  function preview(job, lines) {
    el("pRun").disabled = active(job);
    el("pStop").hidden = !active(job);
    el("pState").classList.toggle("problem", job.status === "failed");
    if (active(job) || job.status === "stopped") {
      el("pState").textContent = STATUS[job.status] + "　" + (lines.at(-1) ?? "");
    } else if (job.status === "done") {
      el("pState").textContent = "版 " + job.meta.version + " の試写です。" + job.seconds + " 秒で描きました。";
      const video = job.outputs.find(item => item.kind === "video");
      if (video) el("pShown").replaceChildren(shown(video, true));
    } else {
      const {message, fixes, steps} = describe(job.response.error);
      el("pState").textContent = [message, ...fixes, ...steps].join("\n");
    }
  }

  async function listJobs() {
    const {jobs} = await call("jobs");
    el("noJobs").hidden = jobs.length > 0;
    el("jobList").replaceChildren(...jobs.map(job => {
      const card = node("article", "", "job");
      card.id = "job-" + job.id;
      return card;
    }));
    for (const job of jobs) {
      if (watched.get(job.id)?.job) paint(job.id);
      watch(job.id);
    }
  }

  function paint(id) {
    const card = el("job-" + id);
    const {job, lines} = watched.get(id);
    if (!card || card.dataset.drawn === job.status + job.count) return;
    card.dataset.drawn = job.status + job.count;
    const top = node("div", "", "row");
    top.append(node("b", job.title), node("span", STATUS[job.status], "status " + job.status), node("span", job.seconds + " 秒", "soft"));
    card.replaceChildren(top);
    if (job.status === "running") {
      const stop = node("button", "中止", "push");
      stop.onclick = guarded(() => call("stop", {id}));
      top.append(stop);
    }
    if (job.status === "failed") {
      const {message, fixes, steps, code, log} = describe(job.response.error);
      card.append(node("p", message, "problem"));
      for (const [title, rows] of [["直す所", fixes], ["次にすること", steps]]) {
        if (!rows.length) continue;
        const list = node("ul");
        list.append(...rows.map(text => node("li", text)));
        card.append(node("h3", title), list);
      }
      card.append(node("p", "分類  " + code + (log ? "　ログ  " + log : ""), "soft"));
    }
    if (job.status === "done") {
      const row = node("div", "", "shown stack");
      row.append(...(job.outputs ?? []).slice(0, 6).map(output => shown(output)));
      const result = job.response.result;
      card.append(row, node("pre", typeof result === "string" ? result : JSON.stringify(result, null, 2)));
    } else if (lines.length) {
      card.append(node("pre", lines.slice(-14).join("\n")));
    }
  }

  // ---- commands
  async function loadCommands() {
    ({groups} = await call("commands"));
    commandList();
  }

  function commandList() {
    const wanted = el("filter").value.trim().toLowerCase();
    el("commandList").replaceChildren(...groups.flatMap(group => {
      const rows = group.commands.filter(row => !wanted || (row.command + " " + row.help).toLowerCase().includes(wanted));
      if (!rows.length) return [];
      return [node("h3", group.title), ...rows.map(row => {
        const button = node("button", row.command);
        button.append(node("small", row.help));
        button.setAttribute("aria-current", String(row === chosen));
        button.onclick = () => form(row);
        return button;
      })];
    }));
  }

  function control(field) {
    const choices = field.kind === "switch" ? ["on", "off"] : field.choices;
    if (choices) {
      const input = node("select");
      input.append(new Option("（指定しない）", ""), ...choices.map(text => new Option(text, text)));
      return input;
    }
    const lines = field.repeated || (field.several && field.kind === "path");
    const input = node(lines ? "textarea" : "input");
    input.placeholder = lines ? "1 行に 1 つ" : field.names ? field.names.join(" ") : field.default === null ? "" : String(field.default);
    return input;
  }

  function form(row) {
    chosen = row;
    commandList();
    el("form").hidden = false;
    el("cTitle").textContent = row.command;
    el("cHelp").textContent = row.help;
    const ordered = [...row.fields].sort((a, b) => Number(b.required) - Number(a.required));
    el("fields").replaceChildren(...ordered.map(field => {
      const label = node("label");
      const name = node("span", (field.option ?? field.name) + (field.required ? "（必須）" : "") + "　" + field.help);
      const input = field.kind === "flag" ? node("input") : control(field);
      input.id = "field-" + field.name;
      if (field.kind === "flag") {
        label.className = "check";
        input.type = "checkbox";
        label.append(input, name);
      } else if (field.kind === "path") {
        const pick = node("span", "", "pick"), button = node("button", "選ぶ");
        button.type = "button";
        button.dataset.pick = input.id;
        pick.append(input, button);
        label.append(name, pick);
      } else {
        label.append(name, input);
      }
      return label;
    }));
  }

  el("filter").oninput = () => { if (groups) commandList(); };
  el("form").onsubmit = guarded(async () => {
    const {values, missing} = filled(chosen.fields, field => {
      const input = el("field-" + field.name);
      return field.kind === "flag" ? input.checked : input.value.trim();
    });
    if (missing.length) throw new Error("必須の欄を入れてください  " + missing.join(" "));
    const job = await call("run", {command: chosen.command, values});
    watch(job.id);
    tab("jobs");
  });

  // ---- file chooser
  /** @type {(path: string) => void} */
  let picked = () => {};
  let folder = "0";
  async function browse(path) {
    const list = await call("list", {path});
    folder = list.path;
    el("where").textContent = list.path;
    el("up").disabled = !list.parent;
    el("up").onclick = guarded(() => browse(list.parent));
    el("entries").replaceChildren(...list.entries.map(entry => {
      const button = node("button", (entry.folder ? "▸ " : "") + entry.name);
      button.onclick = guarded(() => entry.folder ? browse(entry.path) : pick(entry.path));
      return button;
    }));
  }
  function pick(path) {
    el("chooser").close();
    return picked(path);
  }
  async function choose(done) {
    picked = done;
    await browse(folder).catch(() => browse("0"));
    el("chooser").showModal();
  }
  document.addEventListener("click", event => {
    const target = /** @type {HTMLElement | null} */ (/** @type {Element} */ (event.target).closest("[data-pick]"));
    if (!target) return;
    const input = el(target.dataset.pick);
    guarded(() => choose(path => {
      input.value = input.tagName === "TEXTAREA" && input.value.trim() ? input.value.trimEnd() + "\n" + path : path;
      input.focus();
    }))();
  });
  el("here").onclick = guarded(() => pick(folder));
  el("cancelPick").onclick = () => el("chooser").close();
  el("browse").onclick = guarded(() => choose(path => openPage(path)));

  for (const button of all("nav button")) button.onclick = () => tab(button.dataset.tab);
  el("refresh").onclick = guarded(home);
  el("hush").onclick = () => say("");
  el("quit").onclick = guarded(async () => {
    if (!await settled() && !window.confirm("この画面には、残せていない編集か入力の途中があります。捨てて終了しますか？")) return;
    if ([...watched.values()].some(item => active(item.job)) && !window.confirm("動いている処理を中止して終了しますか？")) return;
    await call("quit");
    document.body.replaceChildren(node("p", "ワークベンチを終了しました。この窓は閉じて構いません。"));
  });
  tab("home");
  guarded(home)();
}

if (typeof document !== "undefined") mount();
