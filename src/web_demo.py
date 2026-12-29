"""Local web demo for the BPE tokenizers. Keep in src/ and run:  python src/web_demo.py"""
import json
import os
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from multiprocessing import Process, Queue
from pathlib import Path

from parallel_languages import LANGUAGES, tokenize_language
from tokenizer.tokenizer import Tokenizer

MODEL_DIR = Path(__file__).resolve().parents[1] / "results" / "models"
PREFIX = "balanced_vocabulary_sweep_v1_"
PORT = 8000


def load(name):
    tok = Tokenizer()
    tok.load(MODEL_DIR / f"{PREFIX}{name}_vocab_1024.json")
    return tok


MODELS = {lang: load(f"{lang.lower()}_separate") for lang in ("English", "Hindi", "Nepali")}
SHARED = load("shared_multilingual")


def fmt_token(tok_bytes):
    try:
        return repr(tok_bytes.decode("utf-8"))
    except UnicodeDecodeError:  # token holds only part of a character
        return tok_bytes.hex()


def analyse(language, sentence):
    tok = MODELS[language]
    ids = tok.encode(sentence)
    n_bytes = len(sentence.encode("utf-8"))
    return {
        "bytes": n_bytes,
        "characters": len(sentence),
        "vocab": tok.vocab_size,
        "count": len(ids),
        "per_token": round(n_bytes / len(ids), 2) if ids else 0,
        "shared_count": len(SHARED.encode(sentence)),
        "roundtrip": tok.decode(ids) == sentence,
        "tokens": [
            {"id": i, "bytes": len(tok.vocab[i]), "text": fmt_token(tok.vocab[i]),
             "kind": "merged" if i >= 256 else "byte"}
            for i in ids
        ],
    }


def compare():
    """Time the three languages serially, then in three processes."""
    queue, runs = Queue(), {}
    for mode in ("serial", "parallel"):
        begin = time.time()
        if mode == "serial":
            rows = []
            for lang in LANGUAGES:
                tokenize_language(lang, queue)
                rows.append(queue.get())
        else:
            workers = [Process(target=tokenize_language, args=(lang, queue)) for lang in LANGUAGES]
            for w in workers:
                w.start()
            rows = [queue.get() for _ in workers]
            for w in workers:
                w.join()
        total = time.time() - begin
        rows.sort(key=lambda r: LANGUAGES.index(r[0]))
        runs[mode] = {"total": total, "rows": [
            {"language": l, "pid": pid, "start": a - begin, "end": b - begin, "tokens": n}
            for l, pid, a, b, n in rows]}
    runs["cores"] = os.cpu_count()
    return runs


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BPE Tokenization Demo</title>
<style>
:root{color-scheme:light dark;--bg:#eef1f6;--card:#fff;--ink:#17213a;--mute:#5a6480;--line:#d5dbe7;
  --accent:#3b4cca;--t1:#dfe4ff;--t2:#ffe9b8;--c0:#3b4cca;--c1:#c2571a;--c2:#12806a}
@media (prefers-color-scheme:dark){:root{--bg:#121726;--card:#1b2235;--ink:#e8ebf5;--mute:#a3acc6;
  --line:#2f3952;--accent:#8b98ff;--t1:#2d3766;--t2:#57461c;--c0:#8b98ff;--c1:#f0945a;--c2:#4cc4a8}}
body{font:16px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--ink);max-width:900px;margin:0 auto;padding:2rem 1rem}
h1{font-size:2rem;margin:0}h2{font-size:1.2rem;margin:0 0 .6rem}h3{font-size:1rem;margin:1rem 0 .4rem}
p{color:var(--mute);margin:.4rem 0 1rem}
section{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:1.2rem;margin-top:1rem}
textarea{width:100%;box-sizing:border-box;font:inherit;font-size:1.1rem;padding:.6rem;margin-bottom:.5rem;
  background:var(--bg);color:var(--ink);border:1px solid var(--line);border-radius:6px}
button{font:inherit;font-weight:600;padding:.45rem 1.2rem;border:0;border-radius:6px;background:var(--accent);color:var(--card);cursor:pointer}
button:disabled{opacity:.6}
.chips{font-size:1.15rem}.chips span{display:inline-block;background:var(--t1);border-radius:4px;padding:.1rem .25rem;margin:2px 1px;white-space:pre}
.chips span:nth-child(even){background:var(--t2)}
.chips span.byte{outline:1px dashed var(--mute)}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
td,th{border-bottom:1px solid var(--line);padding:.25rem .5rem;text-align:left}
summary{cursor:pointer;color:var(--accent);margin-top:.5rem}
.lane{display:grid;grid-template-columns:5rem 1fr;gap:.5rem;align-items:center;margin:4px 0}
.track{position:relative;height:1.4rem;background:var(--bg);border-radius:4px}
.bar{position:absolute;top:0;bottom:0;border-radius:4px}
.big{font-size:1.4rem;font-weight:700;color:var(--ink)}
</style></head><body>
<h1>Byte BPE tokenization demo</h1>
<p>Edit a sentence, then press Tokenize (or Ctrl+Enter). Vocabulary size 1024.
Coloured blocks are tokens; a dashed outline marks a single byte.</p>
<main></main>
<section><h2>Serial vs parallel: byte BPE, one model per language</h2>
<p>Runs all three languages one after another, then one process per language.
Uses sample text from each language's test file, not the sentences above.</p>
<button id="cmp">Run comparison</button><div id="result" aria-live="polite"></div></section>
<script>
const samples = {
  English: "The language model tokenizes text into subword units.",
  Hindi: "भाषा मॉडल पाठ को उपशब्द इकाइयों में विभाजित करता है।",
  Nepali: "भाषा मोडेलले पाठलाई उपशब्द एकाइहरूमा विभाजित गर्दछ।"
};
function el(tag, text, cls){
  const e = document.createElement(tag);
  if(text !== undefined) e.textContent = text;
  if(cls) e.className = cls;
  return e;
}
for(const [lang, sample] of Object.entries(samples)){
  const box = el("section"), input = el("textarea"), btn = el("button", "Tokenize"), out = el("div");
  input.rows = 2; input.value = sample; input.setAttribute("aria-label", lang + " sentence");
  async function run(){
    if(!input.value){ out.textContent = "Type a sentence first."; return; }
    try{
      const res = await fetch("/tokenize", {method:"POST",
        body: JSON.stringify({language: lang, sentence: input.value})});
      if(!res.ok) throw new Error();
      show(await res.json());
    }catch(e){
      out.textContent = "Could not tokenize. Check that web_demo.py is still running.";
    }
  }
  function show(d){
    out.replaceChildren();
    out.append(el("p", `Tokens: ${d.count} | Bytes/token: ${d.per_token} | UTF-8 bytes: ${d.bytes} | ` +
      `Characters: ${d.characters} | Vocab: ${d.vocab} | Roundtrip exact: ${d.roundtrip ? "Yes" : "No"}`));
    out.append(el("p", `Shared multilingual tokenizer on the same sentence: ${d.shared_count} tokens`));
    const chips = el("div", undefined, "chips");
    d.tokens.forEach(t => chips.append(el("span", t.text, t.kind)));
    const details = el("details"), table = el("table");
    details.append(el("summary", "Token table"), table);
    const row = (cells, tag) => {
      const tr = el("tr"); cells.forEach(c => tr.append(el(tag, c))); table.append(tr);
    };
    row(["#","ID","Bytes","Token","Type"], "th");
    d.tokens.forEach((t,i) => row([i+1, t.id, t.bytes, t.text, t.kind], "td"));
    out.append(chips, details);
  }
  btn.onclick = run;
  input.onkeydown = e => { if(e.key === "Enter" && (e.ctrlKey || e.metaKey)) run(); };
  box.append(el("h2", lang), input, btn, out);
  document.querySelector("main").append(box);
  run();
}

function lanes(title, run, scale){
  const box = el("div");
  box.append(el("h3", `${title}: ${run.total.toFixed(2)} s`));
  run.rows.forEach((r,i) => {
    const lane = el("div", undefined, "lane"), track = el("div", undefined, "track"), bar = el("div", undefined, "bar");
    bar.style.left = 100*r.start/scale + "%";
    bar.style.width = 100*(r.end-r.start)/scale + "%";
    bar.style.background = `var(--c${i})`;
    track.append(bar); lane.append(el("span", r.language), track); box.append(lane);
  });
  const table = el("table");
  const row = (cells, tag) => { const tr = el("tr"); cells.forEach(c => tr.append(el(tag, c))); table.append(tr); };
  row(["Language","Process ID","Start (s)","End (s)","Tokens"], "th");
  run.rows.forEach(r => row([r.language, r.pid, r.start.toFixed(2), r.end.toFixed(2), r.tokens], "td"));
  box.append(table);
  return box;
}
const cmp = document.getElementById("cmp"), result = document.getElementById("result");
cmp.onclick = async () => {
  cmp.disabled = true;
  result.replaceChildren(el("p", "Running both versions. This can take a while."));
  try{
    const res = await fetch("/parallel", {method:"POST"});
    if(!res.ok) throw new Error();
    const d = await res.json(), s = d.serial.total / d.parallel.total;
    const scale = Math.max(d.serial.total, d.parallel.total);
    result.replaceChildren(
      el("p", `Speedup ${s.toFixed(2)} | Efficiency ${(s/3).toFixed(2)} | CPU cores ${d.cores}`, "big"),
      lanes("Serial", d.serial, scale), lanes("Parallel", d.parallel, scale));
  }catch(e){
    result.replaceChildren(el("p", "The comparison failed. Check the Terminal window for the error."));
  }
  cmp.disabled = false;
};
</script></body></html>"""


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, content_type, body):
        self.send_response(status)
        self.send_header("Content-Type", content_type + "; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self.reply(200, "text/html", PAGE.encode("utf-8"))
        else:
            self.reply(404, "text/plain", b"Not found")

    def do_POST(self):
        if self.path == "/parallel":
            self.reply(200, "application/json", json.dumps(compare()).encode("utf-8"))
            return
        try:
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            result = analyse(data["language"], data["sentence"])
        except (ValueError, KeyError, TypeError):
            self.reply(400, "text/plain", b"Bad request")
            return
        self.reply(200, "application/json", json.dumps(result).encode("utf-8"))


if __name__ == "__main__":
    server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    url = f"http://localhost:{PORT}"
    print(f"Open {url}  (Ctrl+C to stop)")
    webbrowser.open(url)
    server.serve_forever()
