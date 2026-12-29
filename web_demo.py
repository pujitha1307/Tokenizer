"""Local web demo for the BPE tokenizers. Keep in src/ and run:  python src/web_demo.py"""
import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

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


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>BPE Tokenization Demo</title>
<style>
:root{color-scheme:light dark;--line:#8886}
body{font:16px/1.5 system-ui,sans-serif;max-width:860px;margin:2rem auto;padding:0 1rem}
section{border-top:1px solid var(--line);padding:1rem 0}
textarea{width:100%;box-sizing:border-box;font:inherit;padding:.5rem}
button{font:inherit;padding:.4rem 1rem}
.chips span{display:inline-block;border:1px solid var(--line);border-radius:4px;
  padding:0 .35rem;margin:.15rem;white-space:pre}
.chips span.merged{background:#2a7fff33}
table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid var(--line);padding:.2rem .5rem;text-align:left}
</style></head><body>
<h1>BPE tokenization demo</h1>
<p>Edit a sentence, then press Tokenize (or Ctrl+Enter). Vocabulary size 1024.
Highlighted tokens are learned merges.</p>
<main></main>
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
