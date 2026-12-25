"use strict";

// Everything on this page that comes from a model, a repo or GitHub is added as plain
// text with h(). Never use innerHTML here: that text could hold a script.

const $ = (id) => document.getElementById(id);

function h(tag, options = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(options)) {
    if (value === null || value === undefined || value === false) continue;
    if (name === "class") node.className = value;
    else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}

// One of the icons in index.html
function icon(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("class", "icon");
  svg.setAttribute("aria-hidden", "true");
  const use = document.createElementNS("http://www.w3.org/2000/svg", "use");
  use.setAttribute("href", `#d-${name}`);
  svg.append(use);
  return svg;
}

const state = { demo: false, repos: [], repo: null, view: "ask", waiting: null, answered: false, reveal: null, run: null, player: null };

// ---------- talking to the backend ----------

// Browsers can refuse to give us this storage. The page then works without it.
const memory = {
  get(name) { try { return sessionStorage.getItem(name) || ""; } catch { return ""; } },
  set(name, value) { try { sessionStorage.setItem(name, value); } catch { /* not kept */ } },
};
let demoKey = memory.get("devpilot-key");

class Problem extends Error {
  constructor(message, status) { super(message); this.status = status; }
}

async function call(path, body) {
  const headers = {};
  if (body) headers["Content-Type"] = "application/json";
  if (demoKey) headers["X-API-Key"] = demoKey;
  let response;
  try {
    response = await fetch(path, { method: body ? "POST" : "GET", headers, body: body && JSON.stringify(body) });
  } catch {
    throw new Problem("DevPilot didn't answer. If it was asleep, it needs about a minute to wake up. Then try again.", 0);
  }
  const data = await response.json().catch(() => null);
  if (response.ok && data !== null) return data;
  if (response.status === 401) {
    openKey(demoKey ? "That key didn't work. Check it and try again." : "");
    demoKey = "";
    memory.set("devpilot-key", "");
    showKey();
    throw new Problem("Enter the demo key, then try again.", 401);
  }
  const detail = typeof data?.detail === "string" ? data.detail : null;
  throw new Problem(detail || "Something went wrong. Please try again.", response.status);
}

// Shows a waiting panel, runs the work, and blocks a second click until it's done.
async function busy(form, slot, message, work) {
  const button = form.querySelector("button.main");
  if (button.getAttribute("aria-disabled") === "true") return;
  button.setAttribute("aria-disabled", "true");
  const time = h("span", { class: "mono", "aria-hidden": "true" }, "0s");
  const started = Date.now();
  const clock = setInterval(() => { time.textContent = duration((Date.now() - started) / 1000); }, 1000);
  slot.replaceChildren(h("div", { class: "wait", role: "status" }, icon("plane"), h("div", {}, message, " ", time)));
  try {
    await work();
  } finally {
    clearInterval(clock);
    slot.querySelector(":scope > .wait")?.remove();
    button.setAttribute("aria-disabled", "false");
  }
}

const duration = (seconds) => {
  const whole = Math.round(seconds);
  return whole < 60 ? `${whole}s` : `${Math.floor(whole / 60)}m ${whole % 60}s`;
};
const plural = (count, word) => `${count} ${word}${count === 1 ? "" : "s"}`;

// ---------- the demo key ----------

function openKey(problem = "") {
  $("key-error").textContent = problem;
  $("key").value = "";
  if (!$("key-dialog").open) $("key-dialog").showModal();
}

function showKey() {
  $("key-row").hidden = !state.demo;
  $("key-chip").textContent = demoKey ? "Key saved" : "Add demo key";
  $("key-chip").classList.toggle("warn", !demoKey);
}

$("key-chip").addEventListener("click", () => openKey());
$("key-cancel").addEventListener("click", () => $("key-dialog").close());
$("key-dialog").addEventListener("close", () => { state.waiting = null; });
$("key-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const key = $("key").value.trim();
  if (!key) { $("key-error").textContent = "Enter the key first."; return; }
  // A header can only carry simple characters.
  if (!/^[\x21-\x7e]+$/.test(key)) { $("key-error").textContent = "That key has characters a key can't have."; return; }
  demoKey = key;
  memory.set("devpilot-key", key);
  // The request that needed the key goes out again by itself.
  const form = state.waiting;
  state.waiting = null;
  $("key-dialog").close();
  showKey();
  $("ask-error").textContent = $("triage-error").textContent = "";
  form?.requestSubmit();
});

// ---------- moving between screens ----------

const SCREENS = ["ask", "result", "triage", "investigate", "how"];

function show(name, moveFocus = true) {
  if (!SCREENS.includes(name) || (name === "result" && !state.answered)) name = "ask";
  $("repo-hint").textContent = "";
  const needsRepo = name === "triage" && !state.repo;
  if (needsRepo) {
    name = "ask";
    history.replaceState(null, "", "#ask");
    $("repo-hint").textContent = "Add a repo first, then you can triage its issues.";
  }
  state.view = name;
  for (const screen of document.querySelectorAll(".screen")) screen.hidden = screen.id !== name;
  for (const link of document.querySelectorAll(".top nav a")) {
    if (link.hash === `#${name === "result" ? "ask" : name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (name === "investigate") openRecorded();
  else state.player?.pause();
  if (moveFocus) { scrollTo(0, 0); $("main").focus({ preventScroll: true }); }
  if (name === "result") state.reveal?.();
  if (needsRepo) $("repo-hint").scrollIntoView({ block: "center" });
}
addEventListener("hashchange", () => {
  if (location.hash !== "#main") show(location.hash.slice(1));
});

// ---------- choosing a repo ----------

const EXAMPLES = {
  itsdangerous: {
    questions: ["How is a bad signature rejected?", "How are the salt and the secret key combined?", "How do I get a URL-safe token that also expires?"],
    issues: [[126, "Timestamps from the future are accepted"], [370, "Deprecate __version__"], [375, "sha1 breaks on FIPS systems"]],
  },
};
const ANY_REPO = { questions: ["What are the main parts of this project?", "Where are errors handled?", "Where does the program start?"], issues: [] };

const githubName = (repo) => repo.git_url.match(/^https:\/\/github\.com\/([^/]+\/[^/]+)$/)?.[1] || null;

async function loadRepos() {
  const data = await call("/repos");
  state.demo = data.demo;
  state.repos = data.repos;
  const ready = state.repos.filter((repo) => repo.status === "ready");
  const saved = Number(memory.get("devpilot-repo"));
  choose(ready.find((repo) => repo.id === (state.repo?.id ?? saved)) || ready[0] || null);
  showKey();
  $("add-form").querySelector("input").disabled = state.demo;
  $("add-form").querySelector("button").hidden = state.demo;
  $("add-note").textContent = state.demo
    ? "Adding repos is turned off in the online demo. Run DevPilot on your own computer to add yours."
    : "Public Python repos only. A small one takes about a minute.";
  showLiveForm();
}

function showRepos() {
  const ready = state.repos.filter((repo) => repo.status === "ready");
  const select = $("repo-select");
  select.replaceChildren(...(ready.length ? ready.map((repo) => h("option", { value: repo.id }, githubName(repo) || repo.name)) : [h("option", { value: "" }, "No repo yet")]));
  select.disabled = !ready.length;
  if (state.repo) select.value = String(state.repo.id);
  if (!state.repos.length) {
    $("repos").replaceChildren(h("p", {}, state.demo ? "No repo is ready yet. Please come back later." : "No repos yet. Paste a link to add the first one."));
    return;
  }
  $("repos").replaceChildren(...state.repos.map((repo) => {
    const chosen = repo.id === state.repo?.id;
    return h("button", {
      type: "button",
      class: "repo",
      "aria-pressed": String(chosen),
      onclick: () => {
        if (repo.status !== "ready") {
          $("add-note").textContent = `${repo.name} isn't ready for questions. ${repo.status === "failed" ? "Adding it failed, so add it again." : "It's still being added."}`;
          return;
        }
        choose(repo);
        scrollTo(0, 0);
        $("question").focus({ preventScroll: true });
      },
    },
      h("strong", {}, githubName(repo) || repo.name),
      h("span", { class: "mono" }, repo.status === "ready" ? `${plural(repo.files, "file")}, ${plural(repo.chunks, "piece")} of code` : repo.status === "failed" ? "Adding it failed" : "Still being added"),
      repo.status === "ready" ? h("span", { class: "go" }, chosen ? "Chosen" : "Ask about it") : null);
  }));
}

$("repo-select").addEventListener("change", (event) => choose(state.repos.find((repo) => String(repo.id) === event.target.value) || state.repo));

function choose(repo) {
  if (repo?.id !== state.repo?.id) {
    $("ask-result").replaceChildren();
    state.answered = false;
    state.reveal = null;
    $("last-answer").hidden = true;
    $("triage-result").replaceChildren();
    $("ask-error").textContent = $("triage-error").textContent = "";
  }
  state.repo = repo;
  if (repo) memory.set("devpilot-repo", String(repo.id));
  $("repo-chip").hidden = !repo;
  $("repo-chip").textContent = repo?.name || "";
  $("repo-chip").setAttribute("aria-label", `Repo: ${repo?.name}. Change it`);
  $("repo-size").textContent = repo ? `${plural(repo.chunks, "piece")} of code` : "";
  const examples = EXAMPLES[repo?.name] || ANY_REPO;
  $("question").placeholder = examples.questions[0];
  $("ask-examples").replaceChildren(...examples.questions.map((question) => h("button", {
    type: "button",
    onclick: () => { $("question").value = question; scrollTo(0, 0); $("ask-form").requestSubmit(); },
  }, question, icon("arrow"))));
  $("triage-examples").replaceChildren(...examples.issues.map(([number, title]) => h("button", {
    type: "button",
    onclick: () => { $("issue").value = number; $("triage-form").requestSubmit(); },
  }, `#${number} ${title}`)));
  showRepos();
  if (state.view === "result") location.hash = "ask";
}

$("add-form").addEventListener("submit", (event) => {
  event.preventDefault();
  if (state.demo) return;
  const url = $("git-url").value.trim();
  const note = $("add-note");
  if (!/^https:\/\/[^/\s]+\/\S+/.test(url)) { note.textContent = "Paste a full link, such as https://github.com/owner/repo"; return; }
  const slot = $("repos");
  busy(event.target, slot, "Copying the repo, splitting the code and making embeddings.", async () => {
    note.textContent = "";
    try {
      const done = await call("/repos", { git_url: url });
      await loadRepos();
      choose(state.repos.find((repo) => repo.id === done.repo_id) || state.repo);
      $("git-url").value = "";
      note.textContent = `Added: ${plural(done.files, "file")}, ${plural(done.chunks, "piece")} of code.`;
    } catch (problem) {
      note.textContent = problem.message;
      showRepos();
    }
  });
});

// ---------- code ----------

const PYTHON = /(#[^\n]*)|((?:\b[rbfuRBFU]{1,2})?(?:"""[\s\S]*?(?:"""|$)|'''[\s\S]*?(?:'''|$)|"(?:\\.|[^"\\\n])*"?|'(?:\\.|[^'\\\n])*'?))|(@[\w.]+)|\b(False|None|True|and|as|assert|async|await|break|class|continue|def|del|elif|else|except|finally|for|from|global|if|import|in|is|lambda|nonlocal|not|or|pass|raise|return|try|while|with|yield)\b|\b(\d[\w.]*)\b/g;
const COLORS = [null, "c", "s", "d", "k", "n"];

// Returns one list of colored parts for each line.
function paint(code) {
  const lines = [[]];
  const add = (text, color) => text.split("\n").forEach((part, i) => {
    if (i) lines.push([]);
    if (part) lines.at(-1).push(color ? h("span", { class: color }, part) : part);
  });
  let end = 0;
  for (const match of code.matchAll(PYTHON)) {
    add(code.slice(end, match.index));
    add(match[0], COLORS[match.findIndex((group, i) => i > 0 && group !== undefined)]);
    end = match.index + match[0].length;
  }
  add(code.slice(end));
  return lines;
}

function codeBox(source, marks = []) {
  const lines = paint(source.code);
  // Long classes are shortened with "...", and then we can't know the line numbers.
  const exact = lines.length === source.end_line - source.start_line + 1;
  const box = h("pre", { class: "code", tabindex: "0", "aria-label": `Code of ${source.symbol_name}` }, lines.map((parts, i) => {
    const number = source.start_line + i;
    const hit = exact && marks.some(([from, to]) => number >= from && number <= to);
    return h("div", { class: `line${hit ? " hit" : ""}${exact ? "" : " plain"}` }, h("i", { "aria-hidden": "true" }, exact ? String(number) : ""), h("span", {}, parts.length ? parts : " "));
  }));
  const [from, to] = marks[0] || [source.start_line, source.end_line];
  const word = h("span", {}, "Copy");
  const copy = async () => {
    try { await navigator.clipboard.writeText(source.code); word.textContent = "Copied"; } catch { word.textContent = "Can't copy"; }
    setTimeout(() => { word.textContent = "Copy"; }, 1500);
  };
  return h("div", { class: "viewer" },
    h("div", { class: "head" }, h("b", {}, source.file_path),
      h("div", { class: "controls" }, h("span", { class: "chip" }, `Lines ${from}-${to}`), h("button", { type: "button", onclick: copy }, icon("copy"), word))),
    box);
}

function diffBox(diff) {
  const all = diff.replace(/\n+$/, "").split("\n");
  const file = all.find((line) => line.startsWith("+++ "))?.replace(/^\+\+\+ (b\/)?/, "");
  const lines = all.filter((line) => !/^(---|\+\+\+) /.test(line));
  return h("div", { class: "viewer" }, file ? h("div", { class: "head" }, h("b", {}, file)) : null,
    h("pre", { class: "code", tabindex: "0", "aria-label": "The suggested change" }, lines.map((line) =>
      h("div", { class: `line plain${line[0] === "+" ? " add" : line[0] === "-" ? " del" : ""}` }, h("i"), h("span", { class: line.startsWith("@@") ? "c" : null }, line || " ")))));
}

// ---------- text written by a model ----------

const REFERENCE = /([\w./-]*\w)(?::|,?\s+lines?)\s*(\d+)(?:\s*[-\u2010-\u2015]\s*(\d+))?/g;

function findCitations(text, sources) {
  const found = [];
  for (const [, name, from, to] of text.matchAll(REFERENCE)) {
    const start = Number(from), end = Number(to || from);
    // A class and its methods share lines, so take the piece that fits these lines best.
    const miss = (s) => Math.abs(s.start_line - start) + Math.abs(s.end_line - end);
    const [source] = sources.map((s, i) => i)
      .filter((i) => (sources[i].file_path === name || sources[i].file_path.endsWith(`/${name}`) || sources[i].symbol_name === name) && start <= sources[i].end_line && end >= sources[i].start_line)
      .sort((a, b) => miss(sources[a]) - miss(sources[b]));
    if (source !== undefined) found.push({ source, start, end });
  }
  return found;
}

// Handles **bold**, `code` and [citations]. Everything else stays plain text.
function inline(text, sources, onCite) {
  const parts = [];
  let end = 0;
  for (const match of text.matchAll(/\*\*([^*\n]+)\*\*|`([^`\n]+)`|[[\u3010]([^\]\u3011\n]+)[\]\u3011]/g)) {
    const [whole, bold, code, cited] = match;
    let node = null;
    if (bold) node = h("strong", {}, inline(bold, sources, onCite));
    else if (code) node = h("code", {}, code);
    else {
      const citations = findCitations(cited, sources);
      if (citations.length) node = citations.map((c) => h("button", { type: "button", class: "cite", "data-source": c.source, onclick: () => onCite(c.source, [[c.start, c.end]]) }, `${sources[c.source].file_path.split("/").at(-1)}:${c.start}-${c.end}`));
    }
    if (!node) continue;
    parts.push(text.slice(end, match.index), ...[node].flat().flatMap((item, i) => (i ? [" ", item] : [item])));
    end = match.index + whole.length;
  }
  parts.push(text.slice(end));
  return parts.filter((part) => part !== "");
}

function prose(text, sources = [], onCite = () => {}) {
  const blocks = [];
  text.trim().split(/^```.*$/m).forEach((part, i) => {
    if (i % 2) { blocks.push(h("pre", { tabindex: "0" }, h("code", {}, part.replace(/^\n|\n$/g, "")))); return; }
    let list = null;
    let lines = [];
    const flush = () => { if (lines.length) blocks.push(h("p", {}, inline(lines.join(" "), sources, onCite))); lines = []; };
    for (const line of part.split("\n")) {
      const item = line.match(/^\s*(?:([-*\u2022])|\d+[.)])\s+(.*)/);
      const title = line.match(/^#{1,6}\s+(.*)/);
      if (item) {
        flush();
        const tag = item[1] ? "UL" : "OL";
        if (list?.tagName !== tag) blocks.push(list = h(tag));
        list.append(h("li", {}, inline(item[2], sources, onCite)));
      } else if (title) { flush(); list = null; blocks.push(h("h3", {}, inline(title[1], sources, onCite))); }
      else if (!line.trim()) flush();
      else if (list && /^\s+/.test(line) && !lines.length) list.lastChild.append(" ", ...inline(line.trim(), sources, onCite));
      else { list = null; lines.push(line.trim()); }
    }
    flush();
  });
  return blocks;
}

// ---------- ask ----------

$("question").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); $("ask-form").requestSubmit(); }
});

$("ask-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const question = $("question").value.trim();
  const repo = state.repo;
  $("ask-error").textContent = !question ? "Type a question first." : !repo ? "Add a repo first." : "";
  if (!question || !repo) return;
  busy(event.target, $("ask-wait"), "Searching the code and writing the answer.", async () => {
    try {
      const answer = await call("/ask", { repo_id: repo.id, question });
      if (state.repo?.id !== repo.id) return;
      showAnswer(answer, question);
      // Don't pull people away if they went to another screen while they waited.
      if (state.view === "ask") location.hash = "result";
    } catch (problem) {
      if (problem.status === 401) state.waiting = event.target;
      if (state.repo?.id === repo.id) $("ask-error").textContent = problem.message;
    }
  });
});

function showAnswer({ answer, sources, cached }, question) {
  const viewer = h("div", { class: "side" });
  const list = h("div", { class: "sources" });
  const text = h("div", { class: "answer" });
  const reveal = () => {
    const box = viewer.querySelector(".code");
    const hit = box?.querySelector(".hit");
    if (hit) box.scrollTop += hit.getBoundingClientRect().top - box.getBoundingClientRect().top - 40;
  };
  const open = (index, marks = []) => {
    viewer.replaceChildren(codeBox(sources[index], marks));
    reveal();
    for (const button of [...list.children, ...text.querySelectorAll(".cite")]) button.setAttribute("aria-pressed", String(Number(button.dataset.source) === index));
  };
  // The code can be off the screen, so a click has to bring it into view.
  const openAndGo = (index, marks) => {
    open(index, marks);
    const { top, bottom } = viewer.getBoundingClientRect();
    if (bottom < 200 || top > innerHeight - 200) viewer.scrollIntoView({ block: "start" });
  };
  const cited = sources.filter((source) => source.cited).length;
  $("result-meta").replaceChildren(state.repo?.name || "", cited ? h("span", { class: "ok" }, ` · ${plural(cited, "piece")} of code cited`) : "", cached ? " · saved answer, asked before" : "");
  $("result-title").textContent = question;
  $("result-title").className = question.length > 110 ? "long" : "";
  text.append(h("h2", {}, "Answer"), ...prose(answer, sources, openAndGo));
  const order = sources.map((_, i) => i).sort((a, b) => sources[b].cited - sources[a].cited);
  list.append(...order.map((i) => h("button", { type: "button", "data-source": i, onclick: () => openAndGo(i) },
    h("b", {}, sources[i].symbol_name), h("em", { class: sources[i].cited ? "ok" : null }, sources[i].cited ? "Cited" : "Also found"), h("small", {}, `${sources[i].file_path}:${sources[i].start_line}-${sources[i].end_line}`))));
  const filters = h("div", { class: "chips" }, [["All", () => true], ["Cited", (s) => s.cited], ["Also found", (s) => !s.cited]].map(([name, keep], n) => h("button", {
    type: "button",
    "aria-pressed": String(n === 0),
    onclick: (event) => {
      for (const button of filters.children) button.setAttribute("aria-pressed", String(button === event.currentTarget));
      for (const button of list.children) button.hidden = !keep(sources[button.dataset.source]);
    },
  }, name)));
  $("ask-result").replaceChildren(
    h("div", { class: "split" }, text, viewer),
    ...(sources.length ? [h("div", { class: "found" }, h("div", { class: "head" }, h("h2", {}, icon("file"), "Code it looked at"), filters), list)] : []));
  // Start with the code behind the first claim.
  const first = text.querySelector(".cite");
  const citation = first && findCitations(answer, sources).find((c) => c.source === Number(first.dataset.source));
  if (citation) open(citation.source, [[citation.start, citation.end]]);
  else if (sources.length) open(order[0]);
  state.answered = true;
  state.reveal = reveal;
  $("last-answer").hidden = false;
}

// ---------- the agents' steps ----------

const TOOLS = { search_code: "searches the code", get_file: "opens a file", get_issue: "reads the issue", list_issues: "lists the issues", git_log: "reads the git history", run_tests: "runs the tests", write_todos: "updates its plan", task: "gives a helper a job" };
const RESULTS = { search_code: "Search results", get_file: "The file", get_issue: "The issue", git_log: "The newest commits", run_tests: "Test results", task: "The helper's report", write_todos: "The plan" };
const AGENTS = { lead: "Lead agent", first_tests: "Sandbox", first_commits: "Git history", fix_test: "Fix check" };

const sentence = (name) => { const words = name.replaceAll("_", " "); return words[0].toUpperCase() + words.slice(1); };
const shorten = (text, limit = 220) => { const flat = text.replace(/\s+/g, " ").trim(); return flat.length > limit ? `${flat.slice(0, limit).trimEnd()}…` : flat; };
const readJson = (text) => { try { return JSON.parse(text); } catch { return null; } };

function stepItem(step) {
  const agent = step.agent ? AGENTS[step.agent] || sentence(step.agent) : "Agent";
  const data = readJson(step.content);
  let title, body = shorten(step.content);
  if (step.kind === "tool_call") {
    title = TOOLS[step.tool] || `uses ${step.tool}`;
    body = data?.description || data?.query || (data?.path ? `${data.path}${data.start_line ? `, lines ${data.start_line} to ${data.end_line}` : ""}` : data?.number ? `Issue #${data.number}` : data?.todos ? data.todos.map((todo) => todo.content).join(" ") : data?.test_path || "");
    body = shorten(String(body));
  } else if (step.kind === "tool_result") { title = `gets: ${RESULTS[step.tool] || step.tool}`; if (data?.title) body = shorten(data.title); }
  else if (step.kind === "thought") title = "thinks";
  else if (step.kind === "error") title = step.tool ? "has to try something else" : "is stopped by our checks";
  else { title = data ? "writes the report" : "answers"; if (data) body = shorten(data.root_cause || data.summary || ""); }
  const kind = step.kind === "error" ? "problem" : ["first_tests", "first_commits", "fix_test"].includes(step.agent) ? "check" : step.agent === "lead" || !step.agent ? "lead-agent" : "";
  const more = step.content.length > 220 || (data && step.kind === "answer");
  return h("li", { class: kind }, h("div", {}, h("span", { class: "who" }, agent), title[0].toUpperCase() + title.slice(1)), body ? h("p", {}, body) : null,
    more ? h("details", {}, h("summary", {}, "Show everything"), h("pre", {}, data ? JSON.stringify(data, null, 2) : step.content)) : null);
}

// ---------- triage ----------

$("triage-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const error = $("triage-error");
  const repo = state.repo;
  const name = githubName(repo);
  const number = Number($("issue").value.trim().replace(/^#/, ""));
  error.textContent = "";
  if (!name) { error.textContent = "Triage only works with repos on GitHub."; return; }
  if (!Number.isInteger(number) || number < 1) { error.textContent = "Enter an issue number, such as 126."; return; }
  busy(event.target, $("triage-result"), "Reading the issue and searching the code. This can take a few minutes.", async () => {
    try {
      const done = await call("/triage", { repo: name, issue_number: number });
      if (state.repo?.id === repo.id) showTriage(done, name, number);
    } catch (problem) {
      if (problem.status === 401) state.waiting = event.target;
      if (state.repo?.id === repo.id) error.textContent = problem.message;
    }
  });
});

const LABELS = ["bug", "feature", "question", "docs"];

function showTriage({ result, steps, actions }, name, number) {
  const issue = steps.filter((step) => step.kind === "tool_result" && step.tool === "get_issue").map((step) => readJson(step.content)).find((data) => data?.title);
  const color = (label) => (label === "bug" ? " bug" : "");
  $("triage-result").replaceChildren(h("div", { class: "split even" },
    h("div", { class: "glass panel", "aria-live": "polite" },
      h("div", { class: "head" }, h("span", { class: "mono" }, `${name} · Issue #${number}`), h("span", { class: `label${color(result.label)}` }, result.label)),
      h("h2", {}, issue?.title || `Issue #${number}`),
      h("div", {}, h("h3", {}, `Label, ${result.confidence} confidence`), h("ul", { class: "chips" }, LABELS.map((label) => h("li", { class: label === result.label ? `on${color(label)}` : null }, label)))),
      h("div", {}, h("h3", {}, "Summary"), prose(result.summary)),
      result.relevant_files.length ? h("div", {}, h("h3", {}, "Files that matter"), h("ul", { class: "rows" }, result.relevant_files.map((file) => h("li", {}, icon("file"), h("span", { class: "mono" }, file))))) : null,
      h("div", {}, h("h3", {}, "Suggested reply"), h("div", { class: "reply" }, prose(result.reply))),
      actions.length ? h("p", { class: "note" }, `${plural(actions.length, "suggestion")} waiting for you. Approve or reject them in the `, h("a", { href: "/docs" }, "API docs"), ".") : null,
      h("a", { href: `https://github.com/${name}/issues/${number}`, rel: "noopener" }, "Open the issue on GitHub")),
    h("div", { class: "glass panel" }, h("div", { class: "head" }, h("h2", {}, "Agent flight log"), h("span", { class: "mono" }, plural(steps.length, "step"))), h("p", { class: "note" }, "Nothing was posted to GitHub."),
      h("div", { class: "log", tabindex: "0", role: "region", "aria-label": "Agent flight log" }, h("ol", { class: "steps" }, steps.map(stepItem))))));
}

// ---------- investigate ----------

async function openRecorded() {
  if (state.run) return;
  state.run = "loading";
  try {
    state.run = await call("/web/recorded_run.json");
    showRun(state.run, true);
  } catch (problem) {
    state.run = null;
    $("run").replaceChildren(h("p", { class: "error" }, problem.message));
  }
}

function showRun(run, recorded) {
  state.player?.pause();
  state.player = null;
  const steps = h("ol", { class: "steps" }, run.steps.map(stepItem));
  const log = h("div", { class: "log", tabindex: "0", role: "region", "aria-label": "Flight log" }, steps);
  const report = h("div", { "aria-live": "polite" }, reportPanel(run));
  const count = h("span", { class: "mono" }, `${run.steps.length} steps`);
  const bar = h("progress", { max: run.steps.length, value: run.steps.length, "aria-label": "Steps shown" });
  $("run").replaceChildren(
    h("blockquote", { class: "quote" }, h("span", { class: "mono" }, `${recorded ? "Recorded run · bug report" : "Your bug report"} · ${run.repo.split("/").at(-1)}`), run.bug_report),
    h("div", { class: "split" }, h("div", {}, h("h2", {}, "Flight log", count), bar, log), report));
  $("run-controls").replaceChildren();
  if (!recorded) return;

  // The player adds one saved step at a time.
  let next = run.steps.length;
  let timer = null;
  const play = h("button", { type: "button", class: "main" });
  const skip = h("button", { type: "button" }, "Skip to the end");
  const waiting = h("div", { class: "glass panel" }, h("h2", {}, "Final report"), h("p", { class: "note" }, "The report shows up here when the agents are done."));
  const update = () => {
    const done = next >= run.steps.length;
    play.replaceChildren(icon("play"), done ? "Play recorded run" : timer ? "Pause" : "Continue");
    skip.hidden = done;
    count.textContent = done ? `${run.steps.length} steps` : `Step ${next} of ${run.steps.length}`;
    bar.value = next;
    if (!done) { if (!report.contains(waiting)) report.replaceChildren(waiting); }
    else if (report.contains(waiting)) report.replaceChildren(reportPanel(run));
  };
  const add = () => { const item = stepItem(run.steps[next]); item.classList.add("new"); steps.append(item); next += 1; log.scrollTop = log.scrollHeight; };
  const player = {
    pause() { clearInterval(timer); timer = null; update(); },
  };
  play.addEventListener("click", () => {
    if (timer) { player.pause(); return; }
    if (next >= run.steps.length) { next = 0; steps.replaceChildren(); }
    add();
    timer = setInterval(() => { add(); if (next >= run.steps.length) player.pause(); else update(); }, 900);
    update();
  });
  skip.addEventListener("click", () => { while (next < run.steps.length) add(); player.pause(); });
  state.player = player;
  $("run-controls").replaceChildren(skip, play);
  update();
}

function reportPanel(run) {
  const { report } = run;
  const test = report.fix_test;
  const sandbox = !test ? "No fix to test" : test.all_passed ? "All tests pass with the fix" : test.problem || "Some tests still fail";
  return h("div", { class: "glass panel" },
    h("div", { class: "head" }, h("h2", {}, "Final report"), h("span", { class: `chip${report.confidence === "high" ? " ok" : ""}` }, `${sentence(report.confidence)} confidence`)),
    h("div", { class: "cause" },
      h("div", {}, h("h3", {}, "Root cause"), prose(report.root_cause)),
      report.failing_test ? h("div", {}, h("h3", {}, "Failing test"), h("p", {}, h("code", {}, report.failing_test.split("::").at(-1)))) : null),
    report.fix ? h("div", {}, h("h3", {}, "Suggested fix"), diffBox(report.fix)) : null,
    report.evidence.length ? h("div", {}, h("h3", {}, "Evidence"), h("ul", {}, report.evidence.map((item) => h("li", {}, h("code", {}, item.code.trim()), h("br"), h("span", { class: "note" }, `${item.file}:${item.line}. ${item.why}`))))) : null,
    report.suspect_commit ? h("p", {}, "Commit that likely caused it: ", h("code", {}, report.suspect_commit)) : null,
    h("div", { class: "numbers" },
      h("div", {}, h("h3", {}, "Model calls"), h("strong", {}, String(run.model_calls))),
      h("div", {}, h("h3", {}, "Time"), h("strong", {}, duration(run.seconds))),
      h("div", { class: test?.all_passed ? "ok" : null }, h("h3", {}, "Sandbox"), h("strong", {}, sandbox))));
}

// Only your own copy of DevPilot can run it for real.
function showLiveForm() {
  if (state.demo) {
    $("live-slot").replaceChildren(h("p", { class: "note" }, "This is a real run that we saved. The online demo can't start a new one, because that runs the repo's own code."));
    return;
  }
  if ($("live-form")) return;
  const field = (id, label, placeholder, wide) => h("div", { class: wide ? "wide" : null }, h("label", { for: id }, label),
    h(wide ? "textarea" : "input", { id, placeholder, autocomplete: "off", rows: wide ? 3 : null, maxlength: wide ? 4000 : null, "aria-describedby": "live-error" }));
  const error = h("p", { class: "error", id: "live-error", "aria-live": "polite" });
  const wait = h("div");
  const form = h("form", { id: "live-form", class: "glass", novalidate: true },
    h("h2", {}, "Run it on your own repo"),
    h("div", { class: "fields" }, field("live-repo", "Repo", "owner/name"), field("live-branch", "Branch", "main"), field("live-report", "What goes wrong?", "Old tokens fail with BadSignature after the update.", true)),
    h("button", { type: "submit", class: "main" }, "Find the bug"), error, wait);
  form.addEventListener("submit", (event) => {
    event.preventDefault();
    const [repo, branch, bug_report] = ["live-repo", "live-branch", "live-report"].map((id) => $(id).value.trim());
    error.textContent = repo && branch && bug_report ? "" : "Fill in all three fields first.";
    if (error.textContent) return;
    const started = Date.now();
    busy(form, wait, "The agents are working. This takes several minutes.", async () => {
      try {
        const done = await call("/investigate", { repo, branch, bug_report });
        showRun({ ...done, repo, bug_report, seconds: (Date.now() - started) / 1000 }, false);
        $("run").scrollIntoView({ block: "start" });
      } catch (problem) { error.textContent = problem.message; }
    });
  });
  $("live-slot").replaceChildren(form);
}

// ---------- go ----------

show("ask", false);
loadRepos()
  .then(() => show(location.hash.slice(1), false))
  .catch((problem) => { $("repos").replaceChildren(h("p", { class: "error" }, problem.message)); });
