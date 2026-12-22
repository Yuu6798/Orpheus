// Keep unfinished edits: in the workbench as numbered files, otherwise in this browser only.
const PREFIX = "orpheus-edit:";
const LIMIT = 30;

export function shelf(storage, kind, input) {
  const key = PREFIX + kind + ":" + input;
  // The copies of other inputs, oldest first.
  function others() {
    const found = [];
    for (let i = 0; i < storage.length; i++) {
      const name = storage.key(i);
      if (!name?.startsWith(PREFIX) || name === key) continue;
      let saved = "";
      try { saved = String(JSON.parse(storage.getItem(name)).saved); } catch { /* the oldest */ }
      found.push({name, saved});
    }
    return found.sort((a, b) => a.saved < b.saved ? -1 : 1);
  }
  return {
    key,
    // Only the edit state. The fingerprint of the input is part of the key, so another input never sees it.
    // Returns how many other copies had to go because the storage was full.
    write(state) {
      const text = JSON.stringify({version: 1, saved: new Date().toISOString(), state});
      const old = others(), gone = [];
      for (;;) {
        try {
          storage.setItem(key, text);
          break;
        } catch (error) {
          if (old.length) {
            const {name} = old.shift();
            gone.push([name, storage.getItem(name)]);
            storage.removeItem(name);
            continue;
          }
          // It does not fit at all, so the others must not pay for it.
          for (const [name, value] of gone) {
            try { storage.setItem(name, value); } catch { /* another tab took the room */ }
          }
          throw error;
        }
      }
      // Tidy up only after the write has worked.
      for (const {name} of old.slice(0, Math.max(0, old.length - LIMIT + 1))) storage.removeItem(name);
      return gone.length;
    },
    // null when there is no copy. Throws when there is one that cannot be used.
    read() {
      const text = storage.getItem(key);
      if (text === null) return null;
      const value = JSON.parse(text);
      if (value?.version !== 1) throw new Error("version");
      return value;
    },
    clear() { storage.removeItem(key); },
  };
}

function download(name, text) {
  const url = URL.createObjectURL(new Blob([text], {type: "application/json"}));
  const link = document.createElement("a");
  link.href = url;
  link.download = name;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 60000);
}

// read() gives the current edit, null when it equals the input. adopt() applies a kept one or throws.
export function keeper({kind, input, read, adopt, notice}) {
  /** @type {ReturnType<typeof setTimeout> | 0} */
  let timer = 0;
  let host = null, sent = 0, kept = true, number = 0, place = null, warned = false, flying = false, asked = 0, leaving = false;
  const waiting = new Map();
  // Which opening of the page this is. The workbench refuses what comes from a page it has left.
  const view = /^\/view\/([\w-]+)\//.exec(window.location?.pathname ?? "")?.[1] ?? null;
  const tell = data => window.parent.postMessage({orpheus: "page", view, ...data}, "*");
  let store = null;
  try {
    if (input) store = shelf(window.localStorage, kind, input);
  } catch { /* a sandbox or a browser setting blocks it */ }

  function flush() {
    clearTimeout(timer);
    timer = 0;
    const state = read();
    if (host) {
      sent = ++number;
      flying = true;
      tell({type: "edit", id: sent, state});
      return;
    }
    let gone = 0;
    try {
      if (state === null) store?.clear();
      else gone = store?.write(state) ?? 0;
      kept = Boolean(store) || state === null;
    } catch {
      kept = false;
    }
    if (gone) notice("このブラウザの空きが足りず、別の入力で残していた古い編集を消しました。件数 " + gone, true);
    if (!kept && !warned) notice("このブラウザには編集の途中を残せません。閉じる前に保存してください。", true);
    warned = !kept;
  }

  // The person has already agreed in the workbench, so the page does not ask again.
  // Listeners run in the order they were added: a page adds its own after calling keeper().
  window.addEventListener("beforeunload", event => { if (leaving) event.stopImmediatePropagation(); });

  // The page's own check, asked the way a browser does before it leaves.
  function unsaved() {
    const event = /** @type {BeforeUnloadEvent} */ (document.createEvent("BeforeUnloadEvent"));
    event.initEvent("beforeunload", false, true);
    window.dispatchEvent(event);
    return event.defaultPrevented || event.returnValue !== "";
  }
  function settled() {
    if (asked && !flying) tell({type: "flushed", id: asked, safe: !unsaved()});
    if (!flying) asked = 0;
  }

  // A copy that cannot be used never stops the page. It stays until the next edit replaces it.
  function restore() {
    try {
      const value = store?.read();
      if (value && adopt(value.state)) notice("このブラウザに残っていた編集を戻しました。「元に戻す」で読み込み時の内容になります。");
    } catch {
      notice("このブラウザに残っていた編集を読めません。読み込み時の内容で始めます。ここで編集すると、残っていた内容は置き換わります。", true);
    }
  }

  // Tabs with the same input share one copy, and the last writer wins.
  window.addEventListener("storage", event => {
    if (host || !store || event.key !== store.key || event.newValue === event.oldValue) return;
    const mine = read();
    try {
      if (JSON.stringify(event.newValue === null ? null : JSON.parse(event.newValue).state) === JSON.stringify(mine)) return;
    } catch { /* unreadable, so it differs */ }
    if (mine !== null) kept = false;
    notice("同じ内容を開いた別のタブで、残していた編集が変わりました。このタブで編集を続けると、このタブの内容に置き換わります。", true);
  });

  window.addEventListener("message", event => {
    if (window.parent === window || event.source !== window.parent || event.data?.orpheus !== "workbench") return;
    const {type, id, state, message, error} = event.data;
    if (type === "hello" && !host) {
      host = window.parent;
      if (place) tell(place);
      document.documentElement.dataset.workbench = "true";
      if (state !== null && state !== undefined) {
        try {
          if (adopt(state)) notice("前回の続きから始めます。「元に戻す」で読み込み時の内容になります。");
          flush();              // the workbench now holds what this page shows
        } catch (problem) {
          notice(problem.message, true);
        }
      }
    } else if (type === "kept") {
      if (id === sent) flying = false;
      if (id === sent && !timer) kept = !error;
      if (error) notice(message, true);
      settled();
    } else if (type === "flush") {
      asked = id;
      if (timer || (!kept && !flying)) flush();
      settled();
    } else if (type === "leave") {
      leaving = true;
      tell({type: "left", id});
    } else if (type === "saved") {
      waiting.get(id)?.(message, Boolean(error));
      waiting.delete(id);
    }
  });
  if (window.parent !== window) tell({type: "ready", kind, input, answers: true});
  restore();
  window.addEventListener("pagehide", () => { if (timer) flush(); });

  return {
    get hosted() { return Boolean(host); },
    // True when closing the page loses nothing.
    get safe() { return kept && !timer; },
    // Tell the workbench which part is being edited, for the range of a short preview.
    where(start, end) {
      place = {type: "where", start, end};
      if (host) tell(place);
    },
    touch() {
      kept = false;
      clearTimeout(timer);
      timer = setTimeout(flush, host ? 700 : 300);
    },
    // Resolves to the message to show. Without the workbench it is an ordinary download.
    save(name, text, plain) {
      if (!host) {
        if (timer) flush();
        download(name, text);
        kept = true;
        return Promise.resolve({message: plain, error: false});
      }
      const id = ++number;
      tell({type: "save", id, name, text});
      return new Promise(resolve => waiting.set(id, (message, error) => resolve({message, error})));
    },
  };
}
