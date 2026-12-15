"""Build a standalone, offline browser for the exact smoke-test source records."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "artifacts/smoke-20261105"
source = DATA / "selected_sources.jsonl"
expected = json.loads((DATA / "selected_sources.manifest.json").read_text())
assert hashlib.sha256(source.read_bytes()).hexdigest() == expected["sha256"]
rows = [json.loads(line) for line in source.open()]
index = {r["source_id"]: r for r in map(json.loads, (DATA / "paired/sources.jsonl").open())}
for row in rows:
    meta = index[row["source_id"]]
    row.update(split=meta["split"], raw_tokens=meta["raw"]["length"], sft_tokens=meta["sft"]["length"])
counts = {split: {"sources": sum(r["split"] == split for r in rows),
                  "pairs": sum(len(r["pairs"]) for r in rows if r["split"] == split)}
          for split in ("train", "validation")}
payload = json.dumps({"rows": rows, "counts": counts}, ensure_ascii=False).replace("<", "\\u003c")
html = r'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>FineInstructions · smoke data</title>
<style>
:root{color-scheme:light;--paper:#f6f4ef;--ink:#262b29;--muted:#69726e;--line:#dcded6;--accent:#b64425}
*{box-sizing:border-box}body{margin:0;background:var(--paper);color:var(--ink);font:15px/1.55 system-ui,sans-serif}
header{padding:24px 30px 18px;border-bottom:1px solid var(--line);background:#fffefa}h1{font-size:27px;letter-spacing:-.8px;margin:0 0 4px}p{margin:4px 0}.muted{color:var(--muted);font-size:13px}.eyebrow{color:var(--accent);text-transform:uppercase;letter-spacing:1.6px;font-size:11px;font-weight:750}
.toolbar{display:flex;gap:10px;flex-wrap:wrap;margin-top:18px}input,select,button{font:inherit;border:1px solid var(--line);border-radius:7px;padding:9px 12px;background:white;color:var(--ink)}input{flex:1;min-width:230px}button{cursor:pointer}button:hover{border-color:var(--accent)}button:disabled{opacity:.4;cursor:default}button:focus-visible,input:focus-visible,select:focus-visible,summary:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.shell{display:grid;grid-template-columns:260px minmax(0,1fr);max-width:2000px;margin:auto}aside{border-right:1px solid var(--line);padding:16px;max-height:calc(100vh - 220px);overflow:auto;position:sticky;top:0}.source{width:100%;text-align:left;margin:0 0 7px;font-size:12px;line-height:1.4;padding:10px}.source.active{border-color:var(--accent);background:#fbebe4}.source small{display:block;color:var(--muted);margin-top:5px}
main{min-width:0;padding:22px 26px}.meta{margin-bottom:16px;overflow-wrap:anywhere}.tags{display:flex;gap:8px;flex-wrap:wrap;margin:8px 0}.tag{border:1px solid var(--line);border-radius:20px;padding:3px 10px;font-size:12px}.columns{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px}.panel{min-width:0;background:white;border:1px solid var(--line);border-radius:10px;padding:20px}h2{font-size:16px;margin:0 0 12px}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:14px/1.7 system-ui,sans-serif;margin:0}.pair{border-top:1px solid var(--line);padding:14px 0}.pair:first-of-type{border-top:none;padding-top:0}.label{font-size:11px;font-weight:750;letter-spacing:1px;text-transform:uppercase;color:var(--accent);margin-bottom:6px}.answer{margin-top:12px}.template{font-size:11px;color:var(--muted);margin-top:10px}summary{cursor:pointer;font-size:12px;color:var(--muted);margin:10px 0}.rendered{background:#f5f6f1;border-radius:6px;padding:12px;font-family:ui-monospace,monospace;font-size:12px}.note{font-size:12px;color:var(--muted);margin:8px 0 18px}#empty{padding:50px;text-align:center}#listcount{margin-bottom:12px}
@media(max-width:1050px){.columns{grid-template-columns:1fr}.shell{grid-template-columns:210px minmax(0,1fr)}}@media(max-width:650px){aside{display:none}.shell{display:block}header,main{padding:18px}.toolbar input{min-width:100%}}
</style></head><body>
<header><div class="eyebrow">Instruction pretraining / data inspection</div><h1>Raw documents & their instruction pairs</h1>
<p id="counts"></p><p class="muted">Exact smoke subset from FineInstructions Nemotron. Unjudged data; matching sources does not guarantee matching factual coverage.</p>
<div class="toolbar"><input id="search" type="search" aria-label="Search documents, questions, answers or source IDs" placeholder="Search documents, questions, answers or source IDs…"><select id="split" aria-label="Dataset split"><option value="all">All splits</option><option value="train">Training</option><option value="validation">Validation</option></select><button id="previous">← Previous</button><button id="next">Next →</button><button id="random">Random source</button></div>
</header><div class="shell"><aside><div id="listcount" class="muted" aria-live="polite"></div><nav id="list" aria-label="Source documents"></nav></aside><main><div id="empty" hidden>No matching sources.</div><div id="record"><div class="meta"><div class="eyebrow" id="position"></div><div id="tags" class="tags"></div><div class="muted" id="sourceid"></div></div><div class="columns"><section class="panel"><h2>Raw-text arm</h2><div class="note">Full source document. Training adds EOS and draws 2,048-token blocks from the source stream.</div><pre id="raw"></pre></section><section class="panel"><h2>Instruction-only arm</h2><div class="note">All pairs from this source, in stored order. Training uses full-sequence loss on both the question and answer.</div><div id="pairs"></div></section></div></div></main></div>
<script id="records" type="application/json">__PAYLOAD__</script>
<script>
'use strict';
const data=JSON.parse(document.getElementById('records').textContent),rows=data.rows;
const $=id=>document.getElementById(id),num=n=>n.toLocaleString();
const searchable=rows.map(r=>(r.source_id+' '+r.text+' '+r.pairs.map(p=>p.join(' ')).join(' ')).toLowerCase());
let filtered=rows.map((_,i)=>i),pos=Math.max(0,rows.findIndex(r=>r.source_id==='de5aa20d-dc17-4cc4-812f-d4b961f4fcd3'));
$('counts').textContent=num(rows.length)+' sources · '+num(rows.reduce((n,r)=>n+r.pairs.length,0))+' pairs · '+num(data.counts.train.sources)+' training / '+num(data.counts.validation.sources)+' validation sources';
function node(tag,text,cls){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;if(cls)n.className=cls;return n;}
function render(){
 const present=filtered.length>0;$('record').hidden=!present;$('empty').hidden=present;
 $('previous').disabled=!present||pos===0;$('next').disabled=!present||pos===filtered.length-1;$('random').disabled=!present;
 $('list').replaceChildren();$('listcount').textContent=num(filtered.length)+' matching sources';if(!present)return;
 const page=Math.floor(pos/80)*80;
 filtered.slice(page,page+80).forEach((index,j)=>{const r=rows[index],b=node('button',r.text.trim().slice(0,100),'source'+(page+j===pos?' active':''));b.append(node('small',r.split+' · '+r.pairs.length+' pairs'));b.onclick=()=>{pos=page+j;render();};$('list').append(b);});
 const r=rows[filtered[pos]];$('position').textContent='Source '+num(pos+1)+' of '+num(filtered.length);
 $('sourceid').textContent='Source ID: '+r.source_id;$('tags').replaceChildren();
 [r.split,r.pairs.length+' instruction pairs',num(r.raw_tokens)+' raw tokens',num(r.sft_tokens)+' SFT tokens'].forEach(t=>$('tags').append(node('span',t,'tag')));
 $('raw').textContent=r.text;$('pairs').replaceChildren();
 r.pairs.forEach((p,i)=>{const section=node('article',undefined,'pair');section.append(node('div','Pair '+(i+1)+' · Question','label'),node('pre',p[0]));const answer=node('div',undefined,'answer');answer.append(node('div','Answer','label'),node('pre',p[1]));section.append(answer,node('div','Template ID: '+p[2],'template'));const details=node('details');details.append(node('summary','Show training serialization'),node('pre','Question: '+p[0]+'\nAnswer: '+p[1]+'<|endoftext|>','rendered'));section.append(details);$('pairs').append(section);});
 document.title='FineInstructions · '+r.source_id;document.body.dataset.ready='true';
}
function filter(){const q=$('search').value.trim().toLowerCase(),split=$('split').value;filtered=rows.map((_,i)=>i).filter(i=>(split==='all'||rows[i].split===split)&&(!q||searchable[i].includes(q)));pos=0;render();}
let timer;$('search').oninput=()=>{clearTimeout(timer);timer=setTimeout(filter,160);};$('split').onchange=filter;
$('previous').onclick=()=>{if(pos>0){pos--;render();}};$('next').onclick=()=>{if(pos<filtered.length-1){pos++;render();}};$('random').onclick=()=>{pos=Math.floor(Math.random()*filtered.length);render();};render();
</script></body></html>'''
output=DATA/'data_viewer.html'
output.write_text(html.replace('__PAYLOAD__',payload))
print(json.dumps({'html':str(output),'sources':len(rows),'pairs':sum(len(r['pairs']) for r in rows),'bytes':output.stat().st_size}))
