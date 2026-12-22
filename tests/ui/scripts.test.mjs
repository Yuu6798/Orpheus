// Every script inside our HTML pages: it parses, uses only names that exist, and looks up only ids the page has.
// The .mjs files get full checking from tsconfig.web.json; inline scripts are plain JavaScript without types.
import assert from "node:assert/strict";
import {existsSync, readFileSync} from "node:fs";
import {dirname, join} from "node:path";
import test from "node:test";
import {fileURLToPath} from "node:url";
import {execFileSync} from "node:child_process";
import ts from "typescript";

const root = fileURLToPath(new URL("../../", import.meta.url));
const pages = execFileSync("git", ["ls-files", "-co", "--exclude-standard", "*.html"], {cwd: root, encoding: "utf8"})
  .split("\n").filter(Boolean);

// Unknown names, a call that cannot work, a write to a constant, and a name declared twice.
const CODES = new Set([2304, 2552, 2588, 2451, 2349, 2554]);
const options = {allowJs: true, checkJs: true, noEmit: true, strict: false, types: [],
  target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext, lib: ["lib.es2023.d.ts", "lib.dom.d.ts", "lib.dom.iterable.d.ts"]};
const libraries = ts.createCompilerHost(options);

function problems(source) {
  // Python fills __NAME__ in. As a module, a page may reuse names such as "status" that browsers let it shadow.
  const text = source.replace(/\b__[A-Z_]+__\b/g, "null") + "\nexport {};";
  const name = "page.js", file = ts.createSourceFile(name, text, options.target, true, ts.ScriptKind.JS);
  const host = {...libraries,
    getSourceFile: (path, version) => path === name ? file : libraries.getSourceFile(path, version),
    fileExists: path => path === name || libraries.fileExists(path)};
  const program = ts.createProgram([name], options, host);
  return [...program.getSyntacticDiagnostics(file), ...program.getSemanticDiagnostics(file).filter(item => CODES.has(item.code))]
    .map(item => `${file.getLineAndCharacterOfPosition(item.start).line + 1}: ${ts.flattenDiagnosticMessageText(item.messageText, " ")}`);
}

function read(path) {
  const html = readFileSync(join(root, path), "utf8");
  const inline = [];
  for (const [, attributes, body] of html.matchAll(/<script\b([^>]*)>([\s\S]*?)<\/script>/g)) {
    if (/\bsrc=/.test(attributes)) inline.push({outside: attributes});
    else if (!/type="application\/json"/.test(attributes)) {
      // story/viewer.py writes the shared functions into this place, without "export".
      const shared = body.includes("/* PAGE_TOOLS */") && readFileSync(join(root, dirname(path), "page.mjs"), "utf8").replaceAll("\nexport ", "\n");
      inline.push({body: shared ? body.replace("/* PAGE_TOOLS */", () => shared) : body});
    }
  }
  // page.build puts the module of the same name into this place.
  const module = join(root, dirname(path), path.split("/").at(-1).replace(".html", ".mjs"));
  const bundled = inline.some(item => item.body?.includes("ORPHEUS_SCRIPT")) && existsSync(module) ? readFileSync(module, "utf8") : "";
  return {html, inline, bundled};
}

function lookups(source) {
  const helper = /const (\$|\w+) = \(?\w+\)? ?=> document\.getElementById\(\w+\)/.exec(source)?.[1];
  const calls = [...source.matchAll(/getElementById\(["']([\w-]+)["']\)/g), ...source.matchAll(/querySelector(?:All)?\(["']#([\w-]+)["']\)/g)];
  if (helper) calls.push(...source.matchAll(new RegExp(`(?<![\\w.$])${helper.replace("$", "\\$")}\\(["']([\\w-]+)["']\\)`, "g")));
  return {ids: new Set(calls.map(match => match[1])), helper};
}

test("the check itself notices mistakes", () => {
  assert.deepEqual(problems("const a = 1; document.title = String(a);"), []);
  assert.match(problems("const a = 1;\nb(a);").join(), /2: Cannot find name 'b'/);
  assert.match(problems("const a = 1; a = 2;").join(), /constant/);
  assert.match(problems("function broken( {").join(), /1: /);
  assert.deepEqual([...lookups(`const $ = id => document.getElementById(id); $("one"); x.$("no"); document.querySelector("#two")`).ids].sort(), ["one", "two"]);
});

assert.ok(pages.length >= 9, "HTML が見つかりません");
for (const path of pages) {
  const {html, inline, bundled} = read(path);
  test(path + " の script", () => {
    assert.deepEqual(inline.filter(item => item.outside), [], "外のスクリプトを読み込まない");
    // Classic scripts of one page share their names, so check them together.
    const source = inline.map(item => item.body).join("\n;\n");
    assert.deepEqual(problems(source), []);
    // These four belong to the window for good; declaring one stops a classic script.
    assert.doesNotMatch(source, /^(?:const|let|class) (?:top|window|document|location)\b/m);
    const {ids, helper} = lookups(source + "\n" + bundled);
    if (bundled) assert.ok(helper && ids.size > 10, "id を引く書き方が変わりました");
    const made = html + bundled;
    const missing = [...ids].filter(id => !new RegExp(`\\bid\\s*=\\s*["'\`]?${id}\\b`).test(made));
    assert.deepEqual(missing, []);
    const all = [...html.replace(/<script[\s\S]*?<\/script>/g, "").matchAll(/\sid="([^"]+)"/g)].map(match => match[1]);
    assert.equal(new Set(all).size, all.length, "同じ id が 2 つあります");
  });
}
