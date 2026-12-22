// Keep unfinished edits: in the workbench as numbered files, otherwise in this browser only.
const PREFIX = "orpheus-edit:";
const LIMIT = 30;

export function shelf(storage, kind, input) {
  const key = PREFIX + kind + ":" + input;
  function entries() {
    const found = [];
    for (let i = 0; i < storage.length; i++) {
      const name = storage.key(i);
      if (!name?.startsWith(PREFIX)) continue;
      let saved = "";
      try { saved = String(JSON.parse(storage.getItem(name)).saved); } catch { /* the oldest */ }
      found.push({name, saved});
    }
    return found.sort((a, b) => a.saved < b.saved ? -1 : 1);
  }
  return {
    // Only the edit state. The fingerprint of the input is part of the key, so another input never sees it.
    write(state) {
      const text = JSON.stringify({version: 1, saved: new Date().toISOString(), state});
      for (const {name} of entries().filter(entry => entry.name !== key).slice(0, -(LIMIT - 1))) storage.removeItem(name);
      for (;;) {
        try {
          storage.setItem(key, text);
          return;
        } catch (error) {
          const oldest = entries().find(entry => entry.name !== key);
          if (!oldest) throw error;
          storage.removeItem(oldest.name);
        }
      }
    },
    read() {
      const text = storage.getItem(key);
      if (!text) return null;
      const value = JSON.parse(text);
      return value?.version === 1 ? value : null;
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
  let host = null, sent = 0, kept = true, number = 0, place = null;
  const waiting = new Map();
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
      host.postMessage({orpheus: "page", type: "edit", id: sent, state}, "*");
      return;
    }
    try {
      if (state === null) store?.clear();
      else store?.write(state);
      kept = Boolean(store);
    } catch {
      kept = false;
    }
  }

  function restore() {
    let value = null;
    try { value = store?.read(); } catch { /* damaged entry */ }
    if (!value) return;
    try {
      if (adopt(value.state)) notice("このブラウザに残っていた編集を戻しました。「元に戻す」で読み込み時の内容になります。");
    } catch {
      store?.clear();
    }
  }

  window.addEventListener("message", event => {
    if (window.parent === window || event.source !== window.parent || event.data?.orpheus !== "workbench") return;
    const {type, id, state, message, error} = event.data;
    if (type === "hello" && !host) {
      host = window.parent;
      if (place) host.postMessage(place, "*");
      document.documentElement.dataset.workbench = "true";
      if (state !== null && state !== undefined) {
        try {
          if (adopt(state)) notice("前回の続きから始めます。「元に戻す」で読み込み時の内容になります。");
        } catch (problem) {
          notice(problem.message, true);
        }
      }
    } else if (type === "kept") {
      if (id === sent && !timer) kept = !error;
      if (error) notice(message, true);
    } else if (type === "saved") {
      waiting.get(id)?.(message, Boolean(error));
      waiting.delete(id);
    }
  });
  if (window.parent !== window) window.parent.postMessage({orpheus: "page", type: "ready", kind, input}, "*");
  restore();
  window.addEventListener("pagehide", () => { if (timer) flush(); });

  return {
    get hosted() { return Boolean(host); },
    // True when closing the page loses nothing.
    get safe() { return kept && !timer; },
    // Tell the workbench which part is being edited, for the range of a short preview.
    where(start, end) {
      place = {orpheus: "page", type: "where", start, end};
      host?.postMessage(place, "*");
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
      host.postMessage({orpheus: "page", type: "save", id, name, text}, "*");
      return new Promise(resolve => waiting.set(id, (message, error) => resolve({message, error})));
    },
  };
}
