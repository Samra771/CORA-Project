const $ = s => document.querySelector(s);
const COLORS = ["#6ea8fe","#f6c26b","#4cc38a","#e07ad1","#f0716b","#5fd3e0","#a9b4ff"];
let CLASSES = {0:"Case_Based",1:"Genetic_Algorithms",2:"Neural_Networks",3:"Probabilistic_Methods",4:"Reinforcement_Learning",5:"Rule_Learning",6:"Theory"};
const pct = v => (v*100).toFixed(1)+"%";
const esc = s => String(s).replace(/[&<>]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;"}[c]));

async function api(path, opts){
  const res = await fetch(path, opts);
  const body = await res.json().catch(() => ({}));
  if(!res.ok) throw new Error(typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail || body) || res.statusText);
  return body;
}
function post(path, data){
  return api(path, {method:"POST", headers:{"Content-Type":"application/json"}, body:JSON.stringify(data)});
}
function showMsg(el, text, kind="err"){ el.innerHTML = text ? `<div class="msg ${kind}">${esc(text)}</div>` : ""; }

function render(data, target){
  const preds = data.predictions;
  let html = `<div class="chips"><span class="chip">Nodes <b>${data.num_nodes}</b></span>
    <span class="chip">Edges <b>${data.num_edges}</b></span>
    <span class="chip">Predictions <b>${preds.length}</b></span></div><div class="grid">`;
  for(const p of preds){
    const c = COLORS[p.predicted_class_id % COLORS.length];
    const probs = p.probabilites;
    html += `<div class="card" style="--c:${c}">
      <h3>Node ${p.node_index}</h3>
      <div>Predicted: <span class="pred">${esc(p.predicted_class_name)}</span>
        <span class="num"> · ${pct(probs[p.predicted_class_id])} confidence</span></div>
      <div style="margin-top:8px">`;
    probs.forEach((v,i) => {
      html += `<div class="bar ${i===p.predicted_class_id?"top":""}" style="--c:${COLORS[i%COLORS.length]}">
        <span class="nm">${esc(CLASSES[i])}</span>
        <span class="track"><span class="fill" style="width:${(v*100).toFixed(2)}%;display:block"></span></span>
        <span class="num">${pct(v)}</span></div>`;
    });
    html += `</div><details><summary>Raw logits</summary><table>` +
      p.logits.map((l,i)=>`<tr><td>${esc(CLASSES[i])}</td><td>${l.toFixed(4)}</td></tr>`).join("") +
      `</table></details></div>`;
  }
  target.innerHTML = html + "</div>";
}

function parseIndices(text){
  const out = [];
  for(const part of text.split(",").map(s=>s.trim()).filter(Boolean)){
    const m = part.match(/^(\d+)\s*-\s*(\d+)$/);
    if(m){ const a=+m[1], b=+m[2]; if(b<a || b-a>200) throw new Error(`Range "${part}" is invalid or longer than 200 nodes`); for(let i=a;i<=b;i++) out.push(i); }
    else if(/^\d+$/.test(part)) out.push(+part);
    else throw new Error(`"${part}" is not a valid index`);
  }
  if(!out.length) throw new Error("Enter at least one node index");
  return [...new Set(out)];
}

async function guarded(btn, msgEl, fn){
  btn.disabled = true; showMsg(msgEl, "Running model…", "info");
  try{ await fn(); showMsg(msgEl, ""); }
  catch(e){ showMsg(msgEl, e.message); }
  finally{ btn.disabled = false; }
}

$("#runCora").onclick = e => guarded(e.target, $("#coraMsg"), async () => {
  render(await post("/predict/cora_node", {node_indices: parseIndices($("#idx").value)}), $("#coraOut"));
});
$("#rndCora").onclick = () => {
  $("#idx").value = Array.from({length:5}, () => Math.floor(Math.random()*2708)).join(", ");
  $("#runCora").click();
};

$("#gen").onclick = () => {
  const n = Math.max(1, Math.min(50, +$("#nn").value || 4));
  const feats = Array.from({length:n}, () => {
    const v = new Array(1433).fill(0);
    for(let k=0;k<18;k++) v[Math.floor(Math.random()*1433)] = 1;
    return v;
  });
  const src = [], dst = [];
  for(let i=0;i<n;i++){ const j=(i+1)%n; src.push(i,j); dst.push(j,i); }
  $("#nf").value = JSON.stringify(feats);
  $("#ei").value = n>1 ? JSON.stringify([src,dst]) : "";
  showMsg($("#customMsg"), `Generated ${n} sparse binary nodes (about 18 active words each) joined in a ring.`, "info");
};
$("#upl").onclick = () => $("#file").click();
$("#file").onchange = async e => {
  try{
    const d = JSON.parse(await e.target.files[0].text());
    $("#nf").value = JSON.stringify(d.node_features || d);
    $("#ei").value = d.edge_indices ? JSON.stringify(d.edge_indices) : "";
    showMsg($("#customMsg"), "File loaded.", "info");
  }catch(err){ showMsg($("#customMsg"), "Could not read that file as JSON."); }
};
$("#runCustom").onclick = e => guarded(e.target, $("#customMsg"), async () => {
  let nf, ei = null;
  try{ nf = JSON.parse($("#nf").value); }catch{ throw new Error("node_features is not valid JSON"); }
  if($("#ei").value.trim()){ try{ ei = JSON.parse($("#ei").value); }catch{ throw new Error("edge_indices is not valid JSON"); } }
  if(!Array.isArray(nf) || !nf.length) throw new Error("node_features must be a non-empty list of rows");
  render(await post("/predict", {node_features: nf, edge_indices: ei}), $("#customOut"));
});

document.querySelectorAll(".tab").forEach(t => t.onclick = () => {
  document.querySelectorAll(".tab").forEach(x => x.setAttribute("aria-selected", x===t));
  ["cora","custom","info"].forEach(id => $("#"+id).hidden = id !== t.dataset.tab);
});

async function init(){
  try{
    const h = await api("/health");
    $("#dot").className = "dot ok";
    $("#statusText").textContent = "API healthy · " + h.providers.join(", ");
  }catch{ $("#dot").className = "dot bad"; $("#statusText").textContent = "API unreachable"; }
  try{
    const i = await api("/info");
    CLASSES = i.class_mapping;
    $("#infoChips").innerHTML = `<span class="chip">Model <b>${esc(i["Model Name"])}</b></span>
      <span class="chip">Feature dimension <b>${i.feature_dimension}</b></span>
      <span class="chip">Classes <b>${i.num_classes}</b></span>`;
    $("#legend").innerHTML = Object.entries(i.class_mapping).map(([k,v]) =>
      `<span style="--c:${COLORS[k%COLORS.length]}"><i></i>${esc(v)}</span>`).join("");
    $("#inputs").textContent = JSON.stringify(i.inputs, null, 2);
    $("#outputs").textContent = JSON.stringify(i.outputs, null, 2);
  }catch(e){ $("#inputs").textContent = $("#outputs").textContent = "Could not load /info"; }
}
init();
