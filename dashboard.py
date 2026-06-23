from flask import Flask, request, jsonify, render_template_string
import torch
import torch.nn as nn
from torchvision import transforms, models
from pathlib import Path
from PIL import Image
import json
from datetime import datetime

# ── CONFIG ───────────────────────────────────────────────────────────────────
MODEL_PATH   = Path(r"C:\microplastic\models\best_model.pth")
CLASS_NAMES  = ["alkyd", "bead", "cellophane", "degraded", "fiber"]
IMG_SIZE     = 260
DEVICE       = torch.device("cpu")
HISTORY_FILE = Path(r"C:\microplastic\history.json")

STATE_MAP = {
    "alkyd":      {"state": 1, "label": "Trace debris",          "color": "#639922", "stateW": "25%"},
    "bead":       {"state": 2, "label": "Moderate contamination","color": "#EF9F27", "stateW": "50%"},
    "cellophane": {"state": 2, "label": "Moderate contamination","color": "#EF9F27", "stateW": "50%"},
    "degraded":   {"state": 3, "label": "Heavy contamination",   "color": "#D85A30", "stateW": "75%"},
    "fiber":      {"state": 4, "label": "Critical pollution",    "color": "#E24B4A", "stateW": "95%"},
}
# ─────────────────────────────────────────────────────────────────────────────

app = Flask(__name__)

print("Loading model...")
model = models.efficientnet_b2(weights=None)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.2),
    nn.Linear(in_features, 5)
)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.eval()
print("Model ready!")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Underwater Microplastic Detection</title>
<style>
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,BlinkMacSystemFont,'Segoe UI',sans-serif;background:#060d1a;color:#e0e6f0;min-height:100vh;overflow-x:hidden}
@keyframes bubble{0%{transform:translateY(0) scale(1);opacity:.4}50%{opacity:.7}100%{transform:translateY(-100vh) scale(1.3);opacity:0}}
@keyframes pulse{0%,100%{opacity:.5;transform:scale(1)}50%{opacity:1;transform:scale(1.05)}}
@keyframes scanline{0%{transform:translateY(-100%)}100%{transform:translateY(500%)}}
@keyframes fadeUp{from{opacity:0;transform:translateY(16px)}to{opacity:1;transform:translateY(0)}}
@keyframes glow{0%,100%{box-shadow:0 0 8px #1D9E7544}50%{box-shadow:0 0 24px #1D9E75aa}}
@keyframes wave{0%,100%{transform:scaleY(1)}50%{transform:scaleY(1.5)}}
@keyframes spin{to{transform:rotate(360deg)}}
@keyframes shimmer{0%{background-position:-200% 0}100%{background-position:200% 0}}

.bubbles{position:fixed;inset:0;pointer-events:none;z-index:0;overflow:hidden}
.bubble{position:absolute;bottom:-40px;border-radius:50%;background:rgba(29,158,117,.12);border:1px solid rgba(29,158,117,.2)}

.header{position:relative;background:linear-gradient(135deg,#08121e 0%,#0d1f35 100%);border-bottom:1px solid #1a3a5f;padding:18px 32px;display:flex;align-items:center;gap:16px;z-index:2}
.scan-h{position:absolute;left:0;right:0;height:2px;background:linear-gradient(90deg,transparent,#1D9E75,transparent);animation:scanline 3s linear infinite;opacity:.5}
.logo-ring{width:50px;height:50px;border-radius:50%;border:2px solid #1D9E75;display:flex;align-items:center;justify-content:center;animation:glow 2s ease-in-out infinite;flex-shrink:0}
.logo-inner{font-size:22px}
.header h1{font-size:18px;font-weight:700;color:#e0f4ff;letter-spacing:.01em}
.header p{font-size:12px;color:#4a8aaa;margin-top:2px}
.live-badge{display:flex;align-items:center;gap:6px;margin-left:auto;background:#0d2518;border:1px solid #1D9E7544;border-radius:20px;padding:5px 12px}
.live-dot{width:7px;height:7px;border-radius:50%;background:#1D9E75;animation:pulse 1.4s ease-in-out infinite}
.live-txt{font-size:11px;color:#1D9E75;font-weight:600;letter-spacing:.05em}

.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;padding:20px 32px 0;animation:fadeUp .5s ease both}
.stat{background:#091422;border:1px solid #1a3050;border-radius:12px;padding:14px 18px;text-align:center;transition:border-color .2s,transform .2s,box-shadow .2s}
.stat:hover{border-color:#1D9E75;transform:translateY(-3px);box-shadow:0 8px 24px #1D9E7522}
.stat-n{font-size:24px;font-weight:700;color:#1D9E75;font-variant-numeric:tabular-nums}
.stat-l{font-size:10px;color:#4a7a9b;margin-top:4px;text-transform:uppercase;letter-spacing:.07em}

.container{display:grid;grid-template-columns:1fr 1fr;gap:16px;padding:16px 32px 32px;animation:fadeUp .6s ease .1s both}

.card{background:#091422;border:1px solid #1a3050;border-radius:14px;padding:22px;position:relative;overflow:hidden;transition:border-color .2s}
.card:hover{border-color:#1e3a6a}
.scan-c{position:absolute;left:0;right:0;height:1px;background:linear-gradient(90deg,transparent,#1D9E7533,transparent);animation:scanline 5s linear infinite;pointer-events:none}
.card-ttl{font-size:10px;font-weight:700;color:#3a6a8a;text-transform:uppercase;letter-spacing:.1em;margin-bottom:16px}

.drop-zone{border:2px dashed #1a3a5f;border-radius:12px;padding:28px 16px;text-align:center;cursor:pointer;transition:all .3s;background:#06101c;position:relative}
.drop-zone:hover,.drop-zone.drag{border-color:#1D9E75;background:#071a10;box-shadow:inset 0 0 30px #1D9E7511}
.drop-zone input{position:absolute;inset:0;opacity:0;cursor:pointer;width:100%;height:100%}
.drop-icon{width:50px;height:50px;border-radius:50%;background:#0d2518;border:1px solid #1D9E7533;display:flex;align-items:center;justify-content:center;margin:0 auto 12px;font-size:24px;transition:transform .3s}
.drop-zone:hover .drop-icon{transform:scale(1.1)}
.drop-zone p{color:#4a7a9b;font-size:13px;line-height:1.7}
.drop-zone strong{color:#7ab3d4}
#preview{width:100%;border-radius:10px;margin-top:14px;display:none;max-height:220px;object-fit:cover;border:1px solid #1a3050}

.waves{display:flex;align-items:flex-end;gap:3px;height:28px;margin:14px auto 0;justify-content:center}
.wv{width:4px;border-radius:2px;background:#1D9E75;opacity:.5}
.wv:nth-child(1){height:35%;animation:wave 1.1s ease-in-out infinite}
.wv:nth-child(2){height:65%;animation:wave 1.1s ease-in-out infinite .1s}
.wv:nth-child(3){height:50%;animation:wave 1.1s ease-in-out infinite .2s}
.wv:nth-child(4){height:85%;animation:wave 1.1s ease-in-out infinite .3s}
.wv:nth-child(5){height:60%;animation:wave 1.1s ease-in-out infinite .4s}
.wv:nth-child(6){height:40%;animation:wave 1.1s ease-in-out infinite .5s}
.wv:nth-child(7){height:70%;animation:wave 1.1s ease-in-out infinite .6s}

.btn{width:100%;padding:13px;background:linear-gradient(135deg,#0d5c47,#1D9E75);border:none;border-radius:10px;color:#fff;font-size:14px;font-weight:600;cursor:pointer;margin-top:14px;letter-spacing:.03em;transition:opacity .2s,transform .15s;display:flex;align-items:center;justify-content:center;gap:8px}
.btn:hover:not(:disabled){opacity:.88;transform:translateY(-2px)}
.btn:disabled{background:#0d2030;color:#2a5070;cursor:not-allowed}
.spinner{width:16px;height:16px;border:2px solid #ffffff44;border-top-color:#fff;border-radius:50%;animation:spin .7s linear infinite;display:none}

.result-top{display:flex;align-items:center;gap:12px;margin-bottom:18px}
.cls-badge{padding:5px 16px;border-radius:20px;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.07em}
.conf-big{font-size:38px;font-weight:700;margin-left:auto;font-variant-numeric:tabular-nums;transition:color .4s}

.state-section{margin-bottom:18px}
.state-row{display:flex;justify-content:space-between;margin-bottom:6px}
.state-lbl{font-size:10px;color:#3a6a8a}
.state-track{height:8px;background:#060e1c;border-radius:4px;position:relative;overflow:visible}
.state-fill{height:100%;border-radius:4px;transition:width .8s cubic-bezier(.4,0,.2,1),background .4s}
.state-knob{position:absolute;top:50%;transform:translateY(-50%);width:16px;height:16px;border-radius:50%;border:2px solid #060d1a;transition:left .8s cubic-bezier(.4,0,.2,1),background .4s}
.state-name{font-size:12px;font-weight:600;margin-top:8px;transition:color .4s}

.bars-wrap{display:flex;flex-direction:column;gap:9px}
.bar-row{}
.bar-top{display:flex;justify-content:space-between;font-size:12px;margin-bottom:3px}
.bar-cls{color:#7a9ab8}
.bar-pct{font-weight:600}
.bar-track{height:5px;background:#060e1c;border-radius:3px;overflow:hidden}
.bar-fill{height:100%;border-radius:3px;transition:width .7s ease}

.legend{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.leg-item{display:flex;align-items:center;gap:8px;padding:8px 10px;background:#060e1c;border-radius:8px;border:1px solid #1a3050;transition:border-color .2s}
.leg-item:hover{border-color:#1D9E7555}
.leg-dot{width:10px;height:10px;border-radius:50%;flex-shrink:0}
.leg-txt{font-size:11px;color:#6a9ab8}
.leg-st{font-size:10px;color:#2a5060;margin-left:auto}

.hist-wrap{display:flex;flex-direction:column;gap:7px;max-height:200px;overflow-y:auto}
.hist-wrap::-webkit-scrollbar{width:3px}
.hist-wrap::-webkit-scrollbar-track{background:#060e1c}
.hist-wrap::-webkit-scrollbar-thumb{background:#1a3050;border-radius:2px}
.hist-item{display:flex;align-items:center;gap:9px;padding:8px 11px;background:#060e1c;border-radius:8px;border:1px solid #1a3050;font-size:12px;animation:fadeUp .3s ease}
.h-dot{width:8px;height:8px;border-radius:50%;flex-shrink:0}
.h-name{flex:1;color:#4a7a9b;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;font-size:11px}
.h-cls{color:#c0d8e8;font-weight:500}
.h-conf{font-size:11px;margin-left:4px}
.h-time{color:#2a4a60;font-size:10px}
.no-hist{color:#2a5070;font-size:12px;text-align:center;padding:20px}

.empty-result{text-align:center;padding:30px 0;color:#2a5070}
.empty-icon{font-size:36px;margin-bottom:10px;opacity:.4}
.empty-txt{font-size:13px}
</style>
</head>
<body>

<div class="bubbles" id="bubbles"></div>

<div class="header">
  <div class="scan-h"></div>
  <div class="logo-ring"><div class="logo-inner">🔬</div></div>
  <div>
    <h1>Underwater Microplastic Detection System</h1>
    <p>EfficientNet-B2 · 5 polymer classes · Real-time AI analysis</p>
  </div>
  <div class="live-badge">
    <div class="live-dot"></div>
    <span class="live-txt">LIVE</span>
  </div>
</div>

<div class="stats">
  <div class="stat"><div class="stat-n">657</div><div class="stat-l">Training images</div></div>
  <div class="stat"><div class="stat-n">97.3%</div><div class="stat-l">Model accuracy</div></div>
  <div class="stat"><div class="stat-n">5</div><div class="stat-l">Plastic classes</div></div>
  <div class="stat"><div class="stat-n" id="total">0</div><div class="stat-l">Analyses done</div></div>
</div>

<div class="container">

  <div style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <div class="scan-c"></div>
      <div class="card-ttl">Upload microscopy image</div>
      <div class="drop-zone" id="drop-zone">
        <input type="file" id="file-in" accept="image/*">
        <div class="drop-icon">🖼</div>
        <p><strong>Click to upload</strong> or drag &amp; drop</p>
        <p>JPG · PNG · microscopy images supported</p>
        <div class="waves">
          <div class="wv"></div><div class="wv"></div><div class="wv"></div>
          <div class="wv"></div><div class="wv"></div><div class="wv"></div>
          <div class="wv"></div>
        </div>
      </div>
      <img id="preview" src="" alt="preview">
      <button class="btn" id="btn" disabled>
        <div class="spinner" id="spin"></div>
        <span id="btn-txt">⚡ Analyse Image</span>
      </button>
    </div>

    <div class="card">
      <div class="card-ttl">Contamination state legend</div>
      <div class="legend">
        <div class="leg-item"><div class="leg-dot" style="background:#1D9E75"></div><span class="leg-txt">State 0 — Clean</span><span class="leg-st">None</span></div>
        <div class="leg-item"><div class="leg-dot" style="background:#639922"></div><span class="leg-txt">State 1 — Trace</span><span class="leg-st">Low</span></div>
        <div class="leg-item"><div class="leg-dot" style="background:#EF9F27"></div><span class="leg-txt">State 2 — Moderate</span><span class="leg-st">Medium</span></div>
        <div class="leg-item"><div class="leg-dot" style="background:#D85A30"></div><span class="leg-txt">State 3 — Heavy</span><span class="leg-st">High</span></div>
        <div class="leg-item" style="grid-column:span 2"><div class="leg-dot" style="background:#E24B4A"></div><span class="leg-txt">State 4 — Critical pollution</span><span class="leg-st">Danger</span></div>
      </div>
    </div>
  </div>

  <div style="display:flex;flex-direction:column;gap:14px">
    <div class="card">
      <div class="scan-c" style="animation-delay:.8s"></div>
      <div class="card-ttl">Detection result</div>
      <div id="empty-result" class="empty-result">
        <div class="empty-icon">🔍</div>
        <div class="empty-txt">Upload an image to begin analysis</div>
      </div>
      <div id="result-content" style="display:none">
        <div class="result-top">
          <div class="cls-badge" id="cls-badge">—</div>
          <div class="conf-big" id="conf-big">—</div>
        </div>
        <div class="state-section">
          <div class="state-row">
            <span class="state-lbl">Clean (0)</span>
            <span class="state-lbl">Moderate (2)</span>
            <span class="state-lbl">Critical (4)</span>
          </div>
          <div class="state-track">
            <div class="state-fill" id="sf"></div>
            <div class="state-knob" id="sk"></div>
          </div>
          <div class="state-name" id="sn"></div>
        </div>
        <div class="card-ttl">Confidence per class</div>
        <div class="bars-wrap" id="bars"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-ttl">Prediction history</div>
      <div class="hist-wrap" id="hist">
        <div class="no-hist">No predictions yet — upload an image to start</div>
      </div>
    </div>
  </div>

</div>

<script>
const CMAP = {alkyd:'#639922',bead:'#EF9F27',cellophane:'#EF9F27',degraded:'#D85A30',fiber:'#E24B4A'};
const SMAP = {
  alkyd:{w:'25%',l:'calc(25% - 8px)'},
  bead:{w:'50%',l:'calc(50% - 8px)'},
  cellophane:{w:'50%',l:'calc(50% - 8px)'},
  degraded:{w:'75%',l:'calc(75% - 8px)'},
  fiber:{w:'95%',l:'calc(95% - 8px)'}
};

// Bubbles
const bc = document.getElementById('bubbles');
for(let i=0;i<20;i++){
  const b=document.createElement('div');b.className='bubble';
  const s=8+Math.random()*22;
  b.style.cssText=`width:${s}px;height:${s}px;left:${Math.random()*100}%;animation:bubble ${7+Math.random()*10}s ease-in infinite ${Math.random()*9}s`;
  bc.appendChild(b);
}

let selFile=null, total=0;
const fileIn=document.getElementById('file-in');
const btn=document.getElementById('btn');
const dz=document.getElementById('drop-zone');
const prev=document.getElementById('preview');

dz.addEventListener('dragover',e=>{e.preventDefault();dz.classList.add('drag')});
dz.addEventListener('dragleave',()=>dz.classList.remove('drag'));
dz.addEventListener('drop',e=>{e.preventDefault();dz.classList.remove('drag');if(e.dataTransfer.files[0])loadFile(e.dataTransfer.files[0])});
fileIn.addEventListener('change',()=>{if(fileIn.files[0])loadFile(fileIn.files[0])});

function loadFile(f){
  selFile=f;
  const r=new FileReader();
  r.onload=e=>{prev.src=e.target.result;prev.style.display='block';btn.disabled=false};
  r.readAsDataURL(f);
}

btn.addEventListener('click',async()=>{
  if(!selFile)return;
  btn.disabled=true;
  document.getElementById('spin').style.display='block';
  document.getElementById('btn-txt').textContent='Analysing...';
  document.getElementById('empty-result').style.display='none';
  document.getElementById('result-content').style.display='none';

  const fd=new FormData();fd.append('image',selFile);
  try{
    const r=await fetch('/predict',{method:'POST',body:fd});
    const d=await r.json();
    showResult(d);
    addHist(d,selFile.name);
    total++;
    document.getElementById('total').textContent=total;
  }catch(e){alert('Error: '+e.message)}
  finally{
    btn.disabled=false;
    document.getElementById('spin').style.display='none';
    document.getElementById('btn-txt').textContent='⚡ Analyse Image';
  }
});

function showResult(d){
  document.getElementById('result-content').style.display='block';
  const color=CMAP[d.class]||'#1D9E75';
  const sm=SMAP[d.class]||{w:'5%',l:'calc(5% - 8px)'};

  const badge=document.getElementById('cls-badge');
  badge.textContent=d.class.toUpperCase();
  badge.style.cssText=`padding:5px 16px;border-radius:20px;font-size:12px;font-weight:700;text-transform:uppercase;letter-spacing:.07em;background:${color}22;color:${color};border:1px solid ${color}55`;

  document.getElementById('conf-big').textContent=d.confidence.toFixed(1)+'%';
  document.getElementById('conf-big').style.color=color;
  document.getElementById('sf').style.width=sm.w;
  document.getElementById('sf').style.background=`linear-gradient(90deg,#1D9E75,${color})`;
  document.getElementById('sk').style.left=sm.l;
  document.getElementById('sk').style.background=color;
  document.getElementById('sn').textContent=`State ${d.state} — ${d.state_label}`;
  document.getElementById('sn').style.color=color;

  const bars=document.getElementById('bars');
  bars.innerHTML=d.all_confidences.map(item=>{
    const c=CMAP[item.class]||'#1D9E75';
    return `<div class="bar-row">
      <div class="bar-top"><span class="bar-cls">${item.class}</span><span class="bar-pct" style="color:${c}">${item.confidence.toFixed(1)}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${item.confidence}%;background:${c}"></div></div>
    </div>`;
  }).join('');
}

function addHist(d,fname){
  const color=CMAP[d.class]||'#1D9E75';
  const hist=document.getElementById('hist');
  const noHist=hist.querySelector('.no-hist');
  if(noHist)noHist.remove();
  const short=fname.length>24?fname.slice(0,24)+'...':fname;
  const now=new Date().toLocaleTimeString();
  const item=document.createElement('div');
  item.className='hist-item';
  item.innerHTML=`<div class="h-dot" style="background:${color}"></div>
    <span class="h-name">${short}</span>
    <span class="h-cls">${d.class}</span>
    <span class="h-conf" style="color:${color}">${d.confidence.toFixed(1)}%</span>
    <span class="h-time">${now}</span>`;
  hist.prepend(item);
  if(hist.children.length>8)hist.lastChild.remove();
}
</script>
</body>
</html>"""

@app.route("/")
def index():
    return render_template_string(HTML)

@app.route("/predict", methods=["POST"])
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image"}), 400

    file  = request.files["image"]
    image = Image.open(file.stream).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        output = model(tensor)
        probs  = torch.softmax(output, dim=1)[0]

    pred_id    = probs.argmax().item()
    pred_class = CLASS_NAMES[pred_id]
    confidence = probs[pred_id].item() * 100
    state_info = STATE_MAP.get(pred_class, {"state":0,"label":"Clean","color":"#1D9E75","stateW":"5%"})

    all_conf = sorted([
        {"class": CLASS_NAMES[i], "confidence": round(probs[i].item()*100, 2)}
        for i in range(len(CLASS_NAMES))
    ], key=lambda x: x["confidence"], reverse=True)

    record = {"timestamp": datetime.now().isoformat(), "class": pred_class,
              "confidence": round(confidence,2), "state": state_info["state"]}
    hist = []
    if HISTORY_FILE.exists():
        with open(HISTORY_FILE) as f: hist = json.load(f)
    hist.insert(0, record)
    with open(HISTORY_FILE,"w") as f: json.dump(hist[:50], f, indent=2)

    return jsonify({
        "class": pred_class, "confidence": round(confidence,2),
        "state": state_info["state"], "state_label": state_info["label"],
        "color": state_info["color"], "all_confidences": all_conf,
    })

if __name__ == "__main__":
    print("\n" + "="*50)
    print("  MICROPLASTIC DETECTION DASHBOARD")
    print("="*50)
    print("  Open browser at: http://127.0.0.1:5001")
    print("="*50 + "\n")
    app.run(debug=False, port=5001)