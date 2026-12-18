"""Local web UI: compare Aman's raw_135m and sft_low_135m side by side.

Each model is prompted the way it was trained (fixed, no choice):
  raw      -> plain completion: the text exactly as typed, no wrapper (it was trained on raw documents)
  sft_low  -> ChatML, exactly Aman's training format (chat_format.py, no system turn):
              "<|im_start|>user\\n{prompt}<|im_end|>\\n<|im_start|>assistant\\n"

  /home/ansh/miniforge3/bin/python3 scripts/compare_ui.py            # http://localhost:7860
  MODELS_DIR=/path/with/raw_135m,sft_low_135m python3 scripts/compare_ui.py --port 7860 --device cuda

The history is kept in the browser (localStorage). "Download report" saves a self-contained HTML
file to send to teammates; "Markdown" copies the same report as text.
"""
import argparse, json, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(HERE, "../../../../scratch/aman_models"))

TEMPLATES = {
    "completion": ("", ""),                             # raw: the text as typed
    "chatml": ("<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"),  # sft_low
}
MODEL_TEMPLATES = {"raw": "completion", "sft_low": "chatml"}
# where an answer ends: a new turn / new Q&A entry the model starts on its own
TRIM = {"completion": ["\nInstruction:", "\nAnswer:", "\nQuestion:"],
        "chatml": ["<|im_end|>", "<|im_start|>"]}
END_TEXT = "<|endoftext|>"

MODELS, LOCK = {}, threading.Lock()


def load(device):
    for name in MODEL_TEMPLATES:
        path = os.path.join(MODELS_DIR, f"{name}_135m")
        tok = AutoTokenizer.from_pretrained(path)
        dtype = torch.bfloat16 if device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).to(device).eval()
        MODELS[name] = (tok, model)
        print(f"loaded {name} from {os.path.abspath(path)}", flush=True)


@torch.no_grad()
def generate(name, prompt, template, s, device):
    tok, model = MODELS[name]
    pre, mid = TEMPLATES[template]
    full = pre + prompt + mid
    enc = tok(full, return_tensors="pt", add_special_tokens=False).to(device)
    stops = [tok.eos_token_id] + [t for t in [tok.convert_tokens_to_ids("<|im_end|>")]
                                  if t is not None and t != tok.unk_token_id]
    kw = dict(max_new_tokens=int(s["max_new_tokens"]), use_cache=True,
              pad_token_id=tok.eos_token_id, eos_token_id=stops)
    if float(s["repetition_penalty"]) != 1.0:
        kw["repetition_penalty"] = float(s["repetition_penalty"])
    if int(s["no_repeat_ngram"]) > 0:
        kw["no_repeat_ngram_size"] = int(s["no_repeat_ngram"])
    if s["decoding"] == "sample":
        kw.update(do_sample=True, temperature=float(s["temperature"]), top_p=float(s["top_p"]))
        torch.manual_seed(int(s["seed"]))
    else:
        kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
    if s["trim"]:  # stop decoding as soon as the model starts a new turn
        kw.update(stop_strings=TRIM[template], tokenizer=tok)
    t0 = time.time()
    out = model.generate(**enc, **kw)
    new = out[0, enc["input_ids"].shape[1]:]
    raw = tok.decode(new, skip_special_tokens=False)
    hit_eos = bool(len(new)) and int(new[-1]) in stops
    text, cut_at = raw, None
    markers = TRIM[template] + [END_TEXT] if s["trim"] else [END_TEXT, "<|im_end|>"]
    idx = [i for i in (raw.find(m) for m in markers) if i >= 0]
    if idx:
        text, cut_at = raw[:min(idx)], min(idx)
    if hit_eos:
        reason = "end of answer (EOS)"
    elif cut_at is not None and cut_at < len(raw.rstrip()):
        reason = "trimmed: model started a new turn"
    elif len(new) >= kw["max_new_tokens"]:
        reason = "hit the token limit"
    else:
        reason = "stopped"
    return dict(model=name, template=template, prompt_text=full, output=text.strip(),
                full_output=raw, n_tokens=int(len(new)), seconds=round(time.time() - t0, 2),
                stop_reason=reason)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype):
        b = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            self._send(200, PAGE, "text/html; charset=utf-8")
        elif self.path == "/api/info":
            self._send(200, json.dumps(self.server.info), "application/json")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/generate":
            return self._send(404, "not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = req["prompt"].strip()
            if not prompt:
                raise ValueError("empty prompt")
            s = req["settings"]
            with LOCK:  # one generation at a time on the GPU
                res = {"raw": generate("raw", prompt, "completion", s, self.server.device),
                       "sft_low": generate("sft_low", prompt, "chatml", s, self.server.device)}
            self._send(200, json.dumps(res), "application/json")
        except Exception as e:  # report to the page instead of dropping the connection
            self._send(400, json.dumps({"error": f"{type(e).__name__}: {e}"}), "application/json")


PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>raw vs sft_low — side-by-side</title>
<style>
:root{--bg:#f6f5f1;--card:#fff;--ink:#1d1d1b;--muted:#6b6a64;--line:#e2e0d8;--raw:#9a5b13;--sft:#1f5f8b;--ok:#2f7d4f;--warn:#a3462e}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{padding:18px 28px 6px}h1{font-size:20px;margin:0}header p{margin:4px 0 0;color:var(--muted);font-size:13px}
main{max-width:1300px;margin:0 auto;padding:12px 28px 60px}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:16px}
textarea{width:100%;min-height:84px;font:inherit;padding:10px;border:1px solid var(--line);border-radius:8px;resize:vertical}
.row{display:flex;flex-wrap:wrap;gap:14px;align-items:center;margin-top:10px}
label{font-size:13px;color:var(--muted);display:flex;gap:6px;align-items:center}
input[type=number]{width:70px;padding:4px 6px;border:1px solid var(--line);border-radius:6px;font:inherit}
select{padding:4px 6px;border:1px solid var(--line);border-radius:6px;font:inherit;background:#fff}
button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:8px;padding:7px 14px;cursor:pointer}
button.primary{background:var(--ink);color:#fff;border-color:var(--ink)}button:disabled{opacity:.5;cursor:wait}
.chips{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}.chip{font-size:12px;padding:3px 10px;border-radius:20px}
.toolbar{display:flex;gap:8px;align-items:center;margin:22px 0 10px;flex-wrap:wrap}.toolbar .sp{flex:1}
.count{color:var(--muted);font-size:13px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px;margin-bottom:14px}
.q{font-weight:600;white-space:pre-wrap}.meta{color:var(--muted);font-size:12px;margin-top:2px}
.cols{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-top:12px}
@media(max-width:800px){.cols{grid-template-columns:1fr}}
.out{border:1px solid var(--line);border-radius:8px;padding:10px 12px;min-width:0}
.out h3{margin:0 0 6px;font-size:13px;letter-spacing:.4px;text-transform:uppercase}
.out.raw h3{color:var(--raw)}.out.sft h3{color:var(--sft)}
.out pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.55 system-ui,sans-serif;margin:0}
.stat{font-size:12px;color:var(--muted);margin-top:8px}.stat b{font-weight:600;color:var(--ink)}
details{margin-top:6px;font-size:12px;color:var(--muted)}details pre{font:12px/1.5 ui-monospace,monospace!important;background:#f3f2ec;padding:8px;border-radius:6px;color:var(--ink)}
.vote{display:flex;gap:6px;align-items:center;margin-top:10px;font-size:13px;color:var(--muted)}
.vote button{padding:3px 10px;font-size:13px}.vote button.on{background:var(--ink);color:#fff}
textarea.note{min-height:34px;margin-top:8px;font-size:13px}
.err{color:var(--warn);font-size:13px;margin-top:8px}.del{float:right;border:none;color:var(--muted);padding:0 4px}
.tally{font-size:13px;color:var(--muted)}
</style></head><body>
<header><h1>raw vs sft_low — side-by-side (135M)</h1>
<p id="info">Loading…</p></header>
<main>
<div class="panel">
<textarea id="prompt" placeholder="Type a prompt… (Ctrl/⌘+Enter to run)"></textarea>
<div class="chips" id="chips"></div>
<div class="row">
<label>decoding <select id="decoding"><option value="greedy">greedy (as in benchmarks)</option><option value="sample">sampling</option></select></label>
<label class="samp">temp <input type="number" id="temperature" value="0.7" step="0.1" min="0.05"></label>
<label class="samp">top-p <input type="number" id="top_p" value="0.9" step="0.05" min="0.05" max="1"></label>
<label class="samp">seed <input type="number" id="seed" value="0"></label>
</div>
<div class="row">
<label>max new tokens <input type="number" id="max_new_tokens" value="256" min="1" max="1024"></label>
<label>repetition penalty <input type="number" id="repetition_penalty" value="1.0" step="0.05" min="1"></label>
<label>no-repeat n-gram <input type="number" id="no_repeat_ngram" value="0" min="0"></label>
<label><input type="checkbox" id="trim" checked> stop when the model starts a new turn</label>
<span class="sp" style="flex:1"></span>
<button class="primary" id="run">Compare</button>
</div>
<div class="err" id="err"></div>
</div>

<div class="toolbar"><span class="count" id="count"></span><span class="tally" id="tally"></span><span class="sp"></span>
<button id="dl">Download report (.html)</button><button id="md">Copy Markdown</button><button id="json">Download JSON</button><button id="clear">Clear</button></div>
<div id="hist"></div>
</main>
<script>
const SAMPLES=["What is the capital of France?","Explain why the sky is blue in two sentences.","Give me three tips for staying focused while studying.","Write a short poem about the ocean.","If I have 3 apples and buy 5 more, how many apples do I have?","Translate 'Good morning, how are you?' into Spanish.","Write a polite email asking my professor for an extension."];
const $=id=>document.getElementById(id);
let H=JSON.parse(localStorage.getItem("cmp_hist")||"[]");
const save=()=>localStorage.setItem("cmp_hist",JSON.stringify(H));
const esc=s=>String(s).replace(/[&<>"]/g,c=>({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const TNAME={completion:"plain completion",chatml:"ChatML"};
SAMPLES.forEach(s=>{const b=document.createElement("button");b.className="chip";b.textContent=s;b.onclick=()=>{$("prompt").value=s;$("prompt").focus()};$("chips").appendChild(b)});
fetch("/api/info").then(r=>r.json()).then(i=>{$("info").textContent=`${i.models} · device ${i.device} · raw: plain completion (your text as typed) · sft_low: ChatML · each in its training format · history stays in this browser`});
function settings(){return{decoding:$("decoding").value,temperature:+$("temperature").value,top_p:+$("top_p").value,seed:+$("seed").value,max_new_tokens:+$("max_new_tokens").value,repetition_penalty:+$("repetition_penalty").value,no_repeat_ngram:+$("no_repeat_ngram").value,trim:$("trim").checked}}
function syncSamp(){document.querySelectorAll(".samp").forEach(e=>e.style.display=$("decoding").value=="sample"?"":"none")}
$("decoding").onchange=syncSamp;syncSamp();
function sdesc(s){let d=s.decoding=="sample"?`sampling T=${s.temperature} top-p=${s.top_p} seed=${s.seed}`:"greedy";d+=` · ≤${s.max_new_tokens} tok`;if(s.repetition_penalty!=1)d+=` · rep-pen ${s.repetition_penalty}`;if(s.no_repeat_ngram)d+=` · no-repeat ${s.no_repeat_ngram}-gram`;d+=s.trim?" · trimmed at new turn":" · untrimmed";return d}
async function run(){const p=$("prompt").value.trim();if(!p)return;$("run").disabled=true;$("run").textContent="Generating…";$("err").textContent="";
 const s=settings();try{const r=await fetch("/api/generate",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({prompt:p,settings:s})});const j=await r.json();if(j.error)throw new Error(j.error);
 H.unshift({id:Date.now(),time:new Date().toISOString(),prompt:p,settings:s,raw:j.raw,sft:j.sft_low,vote:null,note:""});save();render()}catch(e){$("err").textContent="Error: "+e.message}
 $("run").disabled=false;$("run").textContent="Compare"}
$("run").onclick=run;$("prompt").addEventListener("keydown",e=>{if(e.key=="Enter"&&(e.ctrlKey||e.metaKey))run()});
function outBox(r,cls,title){return `<div class="out ${cls}"><h3>${title} <span style="text-transform:none;letter-spacing:0;font-weight:400;color:var(--muted)">· ${TNAME[r.template]||r.template}</span></h3><pre>${esc(r.output)||"<i>(empty)</i>"}</pre>
<div class="stat"><b>${r.n_tokens}</b> tokens · ${r.seconds}s · ${esc(r.stop_reason)}</div>
<details><summary>exact prompt sent</summary><pre>${esc(r.prompt_text)}</pre></details>
${r.full_output.trim()!==r.output?`<details><summary>full untrimmed output</summary><pre>${esc(r.full_output)}</pre></details>`:""}</div>`}
function render(){$("count").textContent=H.length?`${H.length} comparison${H.length>1?"s":""}`:"No comparisons yet";
 const t={raw:0,tie:0,sft:0};H.forEach(h=>h.vote&&t[h.vote]++);$("tally").textContent=H.some(h=>h.vote)?` · votes: raw ${t.raw} · tie ${t.tie} · sft_low ${t.sft}`:"";
 $("hist").innerHTML=H.map(h=>`<div class="card" data-id="${h.id}"><button class="del" title="delete">✕</button><div class="q">${esc(h.prompt)}</div><div class="meta">${new Date(h.time).toLocaleString()} · ${sdesc(h.settings)}</div>
 <div class="cols">${outBox(h.raw,"raw","raw")}${outBox(h.sft,"sft","sft_low")}</div>
 <div class="vote">Better answer: ${["raw","tie","sft"].map(v=>`<button data-v="${v}" class="${h.vote==v?"on":""}">${v=="sft"?"sft_low":v}</button>`).join("")}</div>
 <textarea class="note" placeholder="Note for teammates (optional)">${esc(h.note)}</textarea></div>`).join("");
 document.querySelectorAll(".card").forEach(c=>{const h=H.find(x=>x.id==c.dataset.id);
  c.querySelectorAll(".vote button").forEach(b=>b.onclick=()=>{h.vote=h.vote==b.dataset.v?null:b.dataset.v;save();render()});
  c.querySelector(".note").oninput=e=>{h.note=e.target.value;save()};
  c.querySelector(".del").onclick=()=>{H=H.filter(x=>x!==h);save();render()}})}
render();
function md(){let o=`# raw vs sft_low (135M) — side-by-side samples\n\nraw gets plain completion (the prompt as typed, no wrapper); sft_low gets ChatML. Each model is prompted in its training format. ${H.length} prompts.\n`;
 const t={raw:0,tie:0,sft:0};H.forEach(h=>h.vote&&t[h.vote]++);if(H.some(h=>h.vote))o+=`\nVotes: raw ${t.raw} · tie ${t.tie} · sft_low ${t.sft}\n`;
 H.slice().reverse().forEach((h,i)=>{o+=`\n---\n\n## ${i+1}. ${h.prompt}\n\n_${sdesc(h.settings)}_\n\n**raw** (${TNAME[h.raw.template]||h.raw.template}; ${h.raw.n_tokens} tok, ${h.raw.stop_reason})\n\n\`\`\`\n${h.raw.output}\n\`\`\`\n\n**sft_low** (ChatML; ${h.sft.n_tokens} tok, ${h.sft.stop_reason})\n\n\`\`\`\n${h.sft.output}\n\`\`\`\n`;
  if(h.vote)o+=`\nBetter: **${h.vote=="sft"?"sft_low":h.vote}**\n`;if(h.note)o+=`\nNote: ${h.note}\n`});return o}
function dl(name,text,type){const a=document.createElement("a");a.href=URL.createObjectURL(new Blob([text],{type}));a.download=name;a.click()}
const stamp=()=>new Date().toISOString().slice(0,16).replace(/[:T]/g,"-");
$("md").onclick=async()=>{await navigator.clipboard.writeText(md());$("md").textContent="Copied ✓";setTimeout(()=>$("md").textContent="Copy Markdown",1500)};
$("json").onclick=()=>dl(`raw_vs_sft_low_${stamp()}.json`,JSON.stringify(H.slice().reverse(),null,1),"application/json");
$("dl").onclick=()=>{const css=document.querySelector("style").outerHTML;
 const t={raw:0,tie:0,sft:0};H.forEach(h=>h.vote&&t[h.vote]++);
 const body=H.slice().reverse().map((h,i)=>`<div class="card"><div class="q">${i+1}. ${esc(h.prompt)}</div><div class="meta">${sdesc(h.settings)}</div><div class="cols">${outBox(h.raw,"raw","raw")}${outBox(h.sft,"sft","sft_low")}</div>${h.vote?`<div class="vote">Better answer: <b style="color:var(--ink)">${h.vote=="sft"?"sft_low":h.vote}</b></div>`:""}${h.note?`<div class="vote">Note: ${esc(h.note)}</div>`:""}</div>`).join("");
 dl(`raw_vs_sft_low_${stamp()}.html`,`<!DOCTYPE html><html><head><meta charset="utf-8"><title>raw vs sft_low — samples</title>${css}</head><body><header><h1>raw vs sft_low — side-by-side samples (135M)</h1><p>raw: plain completion (prompt as typed) · sft_low: ChatML · each in its training format · ${H.length} prompts${H.some(h=>h.vote)?` · votes: raw ${t.raw} · tie ${t.tie} · sft_low ${t.sft}`:""}</p></header><main>${body}</main></body></html>`,"text/html")};
$("clear").onclick=()=>{if(confirm("Delete all comparisons from this browser?")){H=[];save();render()}};
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args()
    load(a.device)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    srv.device = a.device
    srv.info = {"models": "raw_135m vs sft_low_135m", "device": a.device}
    print(f"open http://localhost:{a.port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
