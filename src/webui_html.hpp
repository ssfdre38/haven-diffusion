// Copyright (C) 2026 Daniel Elliott / Barrer Software. All rights reserved.
// SPDX-License-Identifier: AGPL-3.0-only OR LicenseRef-HavenDiffusion-Commercial

#pragma once

#include <string>

namespace haven_diff::webui {

inline std::string get_studio_html() {
    // Split into portable <12 KB raw string chunks to stay well below MSVC C2026 literal limits.
    static constexpr const char kPart1[] = R"HDHTML(<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>haven-diffusion Studio</title>
<link rel="icon" type="image/svg+xml" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='8' fill='%23161b28' stroke='%232c364d'/%3E%3Cpath d='M16 5C17.8 11.2 20.8 14.2 27 16C20.8 17.8 17.8 20.8 16 27C14.2 20.8 11.2 17.8 5 16C11.2 14.2 14.2 11.2 16 5Z' fill='%23ff7b33'/%3E%3C/svg%3E">
<style>
:root{
  --bg:#0b0d12;--surface:#121620;--elev:#181e2c;--border:#252e42;
  --text:#edf1f8;--muted:#8d99b0;--ember:#ff6a2b;--ember2:#ff9f43;
  --ok:#36d399;--warn:#fbbd23;--err:#f87171;--rad:12px;
}
*{box-sizing:border-box;scrollbar-width:thin;scrollbar-color:#2c364e #0e121b}
*::-webkit-scrollbar{width:8px;height:8px}
*::-webkit-scrollbar-track{background:#0e121b;border-radius:999px}
*::-webkit-scrollbar-thumb{background:#2c364e;border-radius:999px;border:2px solid #0e121b}
*::-webkit-scrollbar-thumb:hover{background:var(--ember)}
html,body{margin:0;height:100%;overflow:hidden;background:var(--bg);color:var(--text);font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,Roboto,sans-serif}
body{display:flex;flex-direction:column}
header{
  flex:0 0 auto;display:flex;align-items:center;justify-content:space-between;gap:12px;
  padding:10px 18px;background:linear-gradient(180deg,#111520,#0d1018);
  border-bottom:1px solid var(--border);z-index:20;
}
.brand{display:flex;align-items:center;gap:10px;flex-shrink:0}
.brand h1{margin:0;font-size:17px;font-weight:700;letter-spacing:.2px}
.brand span{font-size:11px;color:var(--ember2);background:rgba(255,106,43,.14);border:1px solid rgba(255,106,43,.35);padding:2px 7px;border-radius:999px;font-weight:600;white-space:nowrap}
.telemetry{display:flex;flex-wrap:wrap;gap:6px;align-items:center;justify-content:flex-end;font-size:12px;color:var(--muted);min-width:0}
.pill{display:inline-flex;align-items:center;gap:6px;padding:4px 10px;border-radius:999px;background:var(--surface);border:1px solid var(--border);white-space:nowrap;max-width:340px;overflow:hidden;text-overflow:ellipsis}
.dot{width:8px;height:8px;border-radius:50%;background:var(--ok);box-shadow:0 0 8px var(--ok);flex-shrink:0}
.dot.busy{background:var(--ember);box-shadow:0 0 10px var(--ember)}
.layout{
  flex:1 1 auto;min-height:0;overflow:hidden;
  display:grid;grid-template-columns:400px minmax(0,1fr);gap:14px;padding:14px 16px;
}
@media(max-width:980px){
  html,body{height:auto;overflow:auto}
  .layout{grid-template-columns:1fr;overflow:visible}
  .controls,.stage{overflow:visible;height:auto}
  .viewport{min-height:340px}
}
.panel{background:var(--surface);border:1px solid var(--border);border-radius:var(--rad);display:flex;flex-direction:column;min-height:0;overflow:hidden}
.controls{padding:0}
.controls-body{flex:1 1 auto;min-height:0;overflow-y:auto;padding:14px;display:flex;flex-direction:column;gap:11px}
.controls-footer{
  flex:0 0 auto;padding:11px 14px;border-top:1px solid var(--border);
  background:linear-gradient(180deg,#111622,#0e121c);display:flex;gap:8px;align-items:center;
}
.controls-footer .btn-ember{flex:1}
label{display:block;font-size:11px;font-weight:600;text-transform:uppercase;letter-spacing:.55px;color:var(--muted);margin-bottom:4px}
textarea,input[type=text],input[type=number],select{
  width:100%;background:var(--elev);color:var(--text);border:1px solid var(--border);
  border-radius:8px;padding:7px 10px;font:inherit;outline:none;transition:border-color .15s;min-width:0;
}
select option{background:#181e2c;color:#edf1f8}
textarea:focus,input:focus,select:focus{border-color:var(--ember)}
textarea{resize:vertical;min-height:68px}
.row{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px}
.row3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:8px}
.slider-row{display:flex;gap:6px;align-items:center;margin-top:4px;min-width:0}
.slider-row input[type=range]{flex:1 1 auto;min-width:0;margin:0;accent-color:var(--ember)}
.presets{display:flex;flex-wrap:wrap;gap:6px;margin-top:5px}
.presets:empty{display:none}
.chip{
  background:var(--elev);color:var(--muted);border:1px solid var(--border);
  border-radius:6px;padding:4px 9px;font-size:11px;font-weight:600;cursor:pointer;
  white-space:nowrap;flex-shrink:0;transition:border-color .15s,color .15s;
}
.chip:hover{border-color:var(--ember);color:var(--text)}
.btn{
  border:1px solid var(--border);background:var(--elev);color:var(--text);
  border-radius:9px;padding:8px 12px;font:600 13px/1 inherit;cursor:pointer;
  display:inline-flex;align-items:center;justify-content:center;gap:6px;white-space:nowrap;transition:.15s;
}
.btn:hover{border-color:var(--ember)}
.btn:disabled{opacity:.45;cursor:not-allowed}
.btn-ember{
  background:linear-gradient(135deg,var(--ember),var(--ember2));border:none;color:#0b0d12;
  font-weight:700;padding:10px 16px;box-shadow:0 6px 20px rgba(255,106,43,.28);
}
.btn-ember:hover{filter:brightness(1.07)}
.actions{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
details{border:1px solid var(--border);border-radius:9px;padding:8px 10px;background:rgba(11,13,18,.38)}
summary{cursor:pointer;font-size:12px;font-weight:600;color:var(--text);user-select:none}
.det-body{display:flex;flex-direction:column;gap:8px;margin-top:10px}
.checkline{
  display:flex;align-items:center;gap:8px;font-size:12px;font-weight:500;
  text-transform:none;letter-spacing:0;color:var(--text);cursor:pointer;margin:2px 0 0;line-height:1.35;
}
.checkline input{width:auto;margin:0;accent-color:var(--ember);flex-shrink:0}
.stage{padding:12px 14px;gap:10px}
.progress-card{flex:0 0 auto;background:var(--elev);border:1px solid var(--border);border-radius:10px;padding:9px 12px}
.prog-head{display:flex;justify-content:space-between;gap:8px;font-size:12px;color:var(--muted);margin-bottom:6px}
.bar{height:6px;background:#0d1018;border-radius:999px;overflow:hidden}
.bar-fill{height:100%;width:0%;background:linear-gradient(90deg,var(--ember),var(--ember2));transition:width .25s ease}
.viewport{
  flex:1 1 auto;min-height:0;background:radial-gradient(circle at 50% 30%,#171d2c,#0d1018 72%);
  border:1px solid var(--border);border-radius:var(--rad);display:flex;
  align-items:center;justify-content:center;padding:12px;position:relative;overflow:hidden;
}
.viewport img{max-width:100%;max-height:100%;width:auto;height:auto;object-fit:contain;border-radius:8px;box-shadow:0 12px 36px rgba(0,0,0,.55);display:none}
.empty{text-align:center;color:var(--muted);max-width:360px}
.meta-bar{flex:0 0 auto;display:flex;flex-wrap:wrap;align-items:center;justify-content:space-between;gap:8px;font-size:12px;color:var(--muted)}
.plan-box{font-size:12px;color:#d6def0;background:rgba(255,106,43,.08);border:1px solid rgba(255,106,43,.3);border-radius:8px;padding:8px 10px;display:none;white-space:pre-wrap}
.gallery-wrap{flex:0 0 auto;display:flex;flex-direction:column;gap:4px}
.gallery-head{display:flex;align-items:center;justify-content:space-between;gap:8px;flex-wrap:wrap}
.gallery-head label{margin:0;display:inline-flex;align-items:center;gap:6px}
.gallery-tools{display:flex;align-items:center;gap:10px}
.gallery-tools .checkline{margin:0;font-size:11px;color:var(--muted)}
.gallery-strip{display:flex;flex-direction:row;gap:8px;overflow-x:auto;overflow-y:hidden;padding:2px 0 4px;min-height:80px;align-items:center}
.gallery-empty{font-size:12px;color:var(--muted);opacity:.7}
.thumb{flex:0 0 74px;width:74px;height:74px;border:1px solid var(--border);border-radius:8px;overflow:hidden;background:var(--elev);cursor:pointer;transition:border-color .15s,transform .12s}
.thumb.latest{border-color:rgba(255,106,43,.65);box-shadow:0 0 0 1px rgba(255,106,43,.25)}
.thumb img{width:100%;height:100%;object-fit:cover;display:block}
.thumb:hover{border-color:var(--ember);transform:translateY(-1px)}
.range-val{float:right;color:var(--ember2);font-weight:700}
</style>
</head>
)HDHTML";

    static constexpr const char kPart2[] = R"HDHTML(<body>
<header>
  <div class="brand">
    <svg width="28" height="28" viewBox="0 0 32 32" fill="none" aria-hidden="true">
      <defs>
        <linearGradient id="emberGrad" x1="4" y1="28" x2="28" y2="4" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stop-color="#ff6a2b"/><stop offset="100%" stop-color="#ff9f43"/>
        </linearGradient>
      </defs>
      <rect width="32" height="32" rx="8" fill="#161b28" stroke="#2c364d"/>
      <path d="M16 5C17.8 11.2 20.8 14.2 27 16C20.8 17.8 17.8 20.8 16 27C14.2 20.8 11.2 17.8 5 16C11.2 14.2 14.2 11.2 16 5Z" fill="url(#emberGrad)"/>
    </svg>
    <h1>haven-diffusion</h1>
    <span>CLEAN-ROOM C++20</span>
  </div>
  <div class="telemetry">
    <div class="pill"><span class="dot" id="statusDot"></span><span id="statusText">Ready</span></div>
    <div class="pill" id="modelPill">Model: --</div>
    <div class="pill" id="backendPill">Backend: --</div>
    <div class="pill" id="hmbPill">HMB: 0</div>
  </div>
</header>

<main class="layout">
  <section class="panel controls">
    <div class="controls-body">
      <div>
        <label for="prompt">Prompt</label>
        <textarea id="prompt" placeholder="cinematic portrait in obsidian forge lighting, crisp detail... (Ctrl+Enter to generate)"></textarea>
      </div>
      <div>
        <label for="negPrompt">Negative Prompt</label>
        <textarea id="negPrompt" style="min-height:46px" placeholder="blurry, lowres, watermark, deformed"></textarea>
      </div>

      <div class="actions">
        <button class="btn" id="planBtn" type="button">NB Plan (HMB)</button>
        <button class="btn" id="prewarmBtn" type="button">Prewarm</button>
      </div>
      <div class="plan-box" id="planBox"></div>

      <div class="row">
        <div>
          <label for="modelSel">Checkpoint</label>
          <select id="modelSel"><option value="">(Active Checkpoint)</option></select>
        </div>
        <div>
          <label for="samplerSel">Sampler</label>
          <select id="samplerSel">
            <option value="auto">Auto (Checkpoint)</option>
            <option value="lcm">LCM (4-8 steps)</option>
            <option value="euler_trailing">Euler Trailing (Lightning)</option>
            <option value="dpmpp2m">DPM++ 2M Karras</option>
            <option value="euler">Euler</option>
            <option value="euler_a">Euler Ancestral</option>
            <option value="flow">Rectified Flow (Euler)</option>
            <option value="flow_heun">Rectified Flow (Heun 2nd-Order)</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label for="loraSel">Live Multi-LoRA Stack</label>
          <select id="loraSel"><option value="">Select LoRA...</option></select>
        </div>
        <div>
          <label for="loraStr">Strength <span class="range-val" id="loraStrVal">0.80</span></label>
          <div class="slider-row">
            <input id="loraStr" type="range" min="0" max="1.5" step="0.05" value="0.80">
            <button class="chip" id="addLoraBtn" type="button">+ Stack</button>
          </div>
        </div>
      </div>
      <div class="presets" id="loraStackChips" style="margin-top:-4px"></div>

      <div class="row">
        <div>
          <label for="widthIn">Width</label>
          <input id="widthIn" type="number" min="64" max="2048" step="8" value="512">
        </div>
        <div>
          <label for="heightIn">Height</label>
          <input id="heightIn" type="number" min="64" max="2048" step="8" value="512">
        </div>
      </div>
      <div class="presets">
        <button class="chip" type="button" data-sz="256x256">256</button>
        <button class="chip" type="button" data-sz="512x512">512</button>
        <button class="chip" type="button" data-sz="512x768">512x768</button>
        <button class="chip" type="button" data-sz="768x512">768x512</button>
        <button class="chip" type="button" data-sz="768x768">768</button>
        <button class="chip" type="button" data-sz="1024x1024">1024</button>
      </div>
      <label class="checkline"><input type="checkbox" id="autocapChk" checked> Native Resolution AutoCap (prevents stretching/cloning)</label>

      <div class="row3">
        <div>
          <label for="stepsIn">Steps</label>
          <input id="stepsIn" type="number" min="1" max="80" value="6">
        </div>
        <div>
          <label for="cfgIn">CFG Scale</label>
          <input id="cfgIn" type="number" min="1" max="20" step="0.1" value="1.5">
        </div>
        <div>
          <label for="seedIn" title="-1 generates a fresh random seed every run">Seed (-1=Rnd)</label>
          <input id="seedIn" type="number" min="-1" value="-1" title="-1 = random seed each generation">
        </div>
      </div>

      <details>
        <summary>img2img / Inpainting (Optional)</summary>
        <div class="det-body">
          <div>
            <label for="initFile">Init PNG Image</label>
            <input id="initFile" type="file" accept="image/png">
          </div>
          <div>
            <label for="maskFile">Mask PNG (White = Inpaint)</label>
            <input id="maskFile" type="file" accept="image/png">
          </div>
          <div>
            <label for="strIn">Denoise Strength <span class="range-val" id="strVal">0.65</span></label>
            <input id="strIn" type="range" min="0.1" max="1.0" step="0.05" value="0.65" style="width:100%;accent-color:var(--ember)">
          </div>
          <button class="btn" id="clearImgBtn" type="button">Clear Init/Mask</button>
        </div>
      </details>

      <details>
        <summary>Regional Split Isolation (Duo Mode)</summary>
        <div class="det-body">
          <label class="checkline"><input type="checkbox" id="regEnable"> Enable Disjoint Left/Right Sub-Tile Isolation</label>
          <div>
            <label for="regLeft">Left Region Prompt</label>
            <input id="regLeft" type="text" placeholder="left character or subject...">
          </div>
          <div>
            <label for="regRight">Right Region Prompt</label>
            <input id="regRight" type="text" placeholder="right character or subject...">
          </div>
        </div>
      </details>
    </div>

    <div class="controls-footer">
      <button class="btn" id="randSeedBtn" type="button" title="Reset Seed to -1 (Random every run)">Rnd (-1)</button>
      <button class="btn btn-ember" id="genBtn" type="button" title="Ctrl+Enter">Generate Image</button>
    </div>
  </section>

  <section class="panel stage">
    <div class="progress-card">
      <div class="prog-head">
        <span id="progLabel">Idle — awaiting prompt</span>
        <span id="progPct">0%</span>
      </div>
      <div class="bar"><div class="bar-fill" id="progBar"></div></div>
    </div>

    <div class="viewport">
      <div class="empty" id="emptyState">
        <p style="font-size:15px;color:var(--text);font-weight:600;margin:0 0 6px">Haven Diffusion Studio</p>
        <p style="margin:0">Zero-dependency ISO C++20 sovereign inference engine with AVX2/FMA kernels, live multi-LoRA overlay, HAVENMEM v2 recall, and RegionalPredictor.</p>
        <p id="setupHint" style="margin:10px 0 0;font-size:12px;color:var(--ember2);display:none"></p>
      </div>
      <img id="resultImg" alt="Generated Output">
    </div>

    <div class="meta-bar">
      <span id="metaInfo">No render yet</span>
      <div class="actions">
        <button class="btn" id="upscaleBtn" type="button" disabled>Upscale 2x + De-Halo</button>
        <button class="btn" id="toImg2ImgBtn" type="button" disabled>Send to img2img</button>
        <a class="btn" id="downloadBtn" download="haven_render.png" style="text-decoration:none;pointer-events:none;opacity:.45">Download PNG</a>
      </div>
    </div>

    <div class="gallery-wrap">
      <div class="gallery-head">
        <label>Session Gallery <span id="galleryCount" style="color:var(--ember2);font-weight:700"></span></label>
        <div class="gallery-tools">
          <label class="checkline" title="Automatically display new images generated by Sanctuary, Haven Server, or other clients"><input type="checkbox" id="autoPreviewChk" checked> Live remote preview</label>
          <button class="chip" id="refreshGalleryBtn" type="button" title="Refresh gallery and telemetry now">↻ Refresh</button>
        </div>
      </div>
      <div class="gallery-strip" id="galleryGrid"><span class="gallery-empty">Generated images appear here</span></div>
    </div>
  </section>
</main>
)HDHTML";

    static constexpr const char kPart3[] = R"HDHTML(<script>
(() => {
  const $ = id => document.getElementById(id);
  let lastB64 = "", initB64 = "", maskB64 = "";
  let loraStack = [];
  let localRequestInFlight = false;
  let lastGalleryRev = -1;
  let lastGalleryKey = "";
  let lastKnownLatest = "";
  let gallerySyncRunning = false;
  let gallerySyncPending = false;
  let sseSource = null;
  let sseRetryTimer = null;

  function fmtSec(ms) {
    return ms >= 1000 ? (ms / 1000).toFixed(1) + "s" : ms + "ms";
  }

  function renderLoraChips() {
    const el = $("loraStackChips");
    el.innerHTML = "";
    loraStack.forEach((item, idx) => {
      const b = document.createElement("button");
      b.className = "chip";
      b.type = "button";
      b.textContent = `${item.name} (${item.strength.toFixed(2)}) ×`;
      b.onclick = () => { loraStack.splice(idx, 1); renderLoraChips(); };
      el.appendChild(b);
    });
  }
  $("addLoraBtn").onclick = () => {
    const name = $("loraSel").value;
    if (!name) return;
    const strength = Number($("loraStr").value);
    const existing = loraStack.find(x => x.name === name);
    if (existing) existing.strength = strength;
    else loraStack.push({name, strength});
    $("loraSel").value = "";
    renderLoraChips();
  };

  function setBusy(b, msg) {
    $("genBtn").disabled = b;
    $("upscaleBtn").disabled = b || !lastB64;
    $("statusDot").className = b ? "dot busy" : "dot";
    $("statusText").textContent = msg || (b ? "Generating..." : "Ready");
  }

  function showImage(b64, metaText, url) {
    lastB64 = b64;
    const src = "data:image/png;base64," + b64;
    $("resultImg").src = src;
    $("resultImg").style.display = "block";
    $("emptyState").style.display = "none";
    $("metaInfo").textContent = metaText;
    $("upscaleBtn").disabled = false;
    $("toImg2ImgBtn").disabled = false;
    const dl = $("downloadBtn");
    dl.href = url || src;
    dl.style.pointerEvents = "auto";
    dl.style.opacity = "1";
  }

  async function readFileB64(file) {
    return new Promise((res, rej) => {
      const r = new FileReader();
      r.onload = () => {
        const s = String(r.result || "");
        const idx = s.indexOf(",");
        res(idx >= 0 ? s.slice(idx + 1) : s);
      };
      r.onerror = rej;
      r.readAsDataURL(file);
    });
  }

  $("prompt").addEventListener("keydown", e => {
    if ((e.ctrlKey || e.metaKey) && e.key === "Enter" && !$("genBtn").disabled) {
      e.preventDefault();
      $("genBtn").click();
    }
  });
  $("initFile").addEventListener("change", async e => {
    if (e.target.files[0]) initB64 = await readFileB64(e.target.files[0]);
  });
  $("maskFile").addEventListener("change", async e => {
    if (e.target.files[0]) maskB64 = await readFileB64(e.target.files[0]);
  });
  $("clearImgBtn").onclick = () => {
    initB64 = ""; maskB64 = "";
    $("initFile").value = ""; $("maskFile").value = "";
    $("progLabel").textContent = "Cleared init/mask images";
  };
  $("loraStr").oninput = e => $("loraStrVal").textContent = Number(e.target.value).toFixed(2);
  $("strIn").oninput = e => $("strVal").textContent = Number(e.target.value).toFixed(2);
  $("randSeedBtn").onclick = () => $("seedIn").value = -1;

  document.querySelectorAll(".chip[data-sz]").forEach(btn => {
    btn.onclick = () => {
      const [w, h] = btn.dataset.sz.split("x");
      $("widthIn").value = w; $("heightIn").value = h;
    };
  });

  function extractGalleryName(url) {
    if (!url || typeof url !== "string") return "";
    const idx = url.indexOf("/gallery/");
    if (idx < 0) return "";
    try { return decodeURIComponent(url.slice(idx + 9)); } catch (_) { return url.slice(idx + 9); }
  }

  async function loadGalleryImage(name, labelPrefix) {
    if (!name) return false;
    try {
      const url = "/gallery/" + encodeURIComponent(name);
      const resp = await fetch(url, { cache: "no-store" });
      if (!resp.ok) return false;
      const blob = await resp.blob();
      const b64 = await readFileB64(blob);
      showImage(b64, (labelPrefix || "Gallery") + " · " + name, url);
      $("downloadBtn").download = name;
      return true;
    } catch (_) {
      return false;
    }
  }

  async function refreshGallery(force = false) {
    if (gallerySyncRunning) {
      gallerySyncPending = true;
      return null;
    }
    gallerySyncRunning = true;
    try {
      const resp = await fetch("/api/gallery", { cache: "no-store" });
      if (!resp.ok) return null;
      const gs = await resp.json();
      const allImgs = Array.isArray(gs.images) ? gs.images : [];
      const total = Number(gs.total !== undefined ? gs.total : allImgs.length);
      const rev = Number(gs.rev || 0);
      if (rev > lastGalleryRev) lastGalleryRev = rev;
      if (allImgs.length && !lastKnownLatest) lastKnownLatest = allImgs[0];

      const cnt = $("galleryCount");
      if (cnt) cnt.textContent = total ? `(${total})` : "";

      const imgs = allImgs.slice(0, 64);
      const key = total + "|" + imgs.join("|");
      if (!force && key === lastGalleryKey) {
        return { total, rev, latest: imgs[0] || "" };
      }
      lastGalleryKey = key;

      const gg = $("galleryGrid");
      gg.innerHTML = "";
      if (!imgs.length) {
        gg.innerHTML = '<span class="gallery-empty">Generated images appear here</span>';
        return { total: 0, rev, latest: "" };
      }
      imgs.forEach((name, idx) => {
        const div = document.createElement("div");
        div.className = idx === 0 ? "thumb latest" : "thumb";
        const im = document.createElement("img");
        im.src = "/gallery/" + encodeURIComponent(name);
        im.alt = name;
        im.loading = "lazy";
        im.decoding = "async";
        div.title = name;
        div.onclick = () => loadGalleryImage(name, "Gallery");
        div.appendChild(im);
        gg.appendChild(div);
      });
      return { total, rev, latest: imgs[0] || "" };
    } catch (_) {
      return null;
    } finally {
      gallerySyncRunning = false;
      if (gallerySyncPending) {
        gallerySyncPending = false;
        refreshGallery(true);
      }
    }
  }

  function handleRemoteGalleryUpdate(rev, latestImg) {
    const cleanRev = Number.isFinite(rev) ? rev : 0;
    const cleanImg = typeof latestImg === "string" ? latestImg : "";
    if (lastGalleryRev < 0) {
      lastGalleryRev = cleanRev;
      if (cleanImg) lastKnownLatest = cleanImg;
      return;
    }
    const changed = (cleanRev > lastGalleryRev) || (cleanImg && cleanImg !== lastKnownLatest);
    if (!changed) return;

    if (cleanRev > lastGalleryRev) lastGalleryRev = cleanRev;
    if (cleanImg) lastKnownLatest = cleanImg;
    refreshGallery(true);

    const autoChk = $("autoPreviewChk");
    if (!localRequestInFlight && autoChk && autoChk.checked && cleanImg) {
      loadGalleryImage(cleanImg, "Live Sync");
    }
  }

  async function refreshTelemetry() {
    try {
      const r = await fetch("/api/telemetry", { cache: "no-store" });
      if (!r.ok) return;
      const t = await r.json();
      const mTxt = "Model: " + (t.model_name || "none") + " (" + (t.model_family || "?") + ")";
      $("modelPill").textContent = mTxt;
      $("modelPill").title = mTxt;
      $("backendPill").textContent = "Backend: " + (t.backend || "CPU");
      $("hmbPill").textContent = "HMB: " + (t.hmb_memories || 0);
      const hint = $("setupHint");
      if (hint) {
        if (!t.model_loaded && t.models_dir) {
          hint.style.display = "block";
          hint.textContent = "No checkpoint loaded yet — drop any SD1.5, SDXL, Flux.1, or DiffusionForge .safetensors/.gguf model into: " + t.models_dir + " (then refresh or pick from Checkpoint)";
        } else {
          hint.style.display = "none";
        }
      }
      if (!localRequestInFlight) {
        setBusy(Boolean(t.busy), t.busy ? "Remote render in progress..." : "Ready");
      }
      handleRemoteGalleryUpdate(Number(t.gallery_rev || 0), t.latest_image || "");
    } catch (_) {}
  }

  async function refreshLists() {
    try {
      const [ms, ls] = await Promise.all([
        fetch("/api/models", { cache: "no-store" }).then(r => r.json()),
        fetch("/api/loras", { cache: "no-store" }).then(r => r.json()),
      ]);
      const msel = $("modelSel");
      const curM = msel.value;
      msel.innerHTML = '<option value="">(Active Checkpoint)</option>';
      (ms.models || []).forEach(m => {
        const o = document.createElement("option");
        o.value = m; o.textContent = m; msel.appendChild(o);
      });
      if (curM) msel.value = curM;

      const lsel = $("loraSel");
      const curL = lsel.value;
      lsel.innerHTML = '<option value="">Select LoRA...</option>';
      (ls.loras || []).forEach(l => {
        const o = document.createElement("option");
        o.value = l; o.textContent = l; lsel.appendChild(o);
      });
      if (curL) lsel.value = curL;
    } catch (_) {}
    await refreshGallery(true);
  }
)HDHTML";

    static constexpr const char kPart4[] = R"HDHTML(
  // Live SSE step + cross-client gallery stream with auto-reconnect
  function connectSse() {
    if (sseRetryTimer) { clearTimeout(sseRetryTimer); sseRetryTimer = null; }
    if (sseSource) { try { sseSource.close(); } catch (_) {} sseSource = null; }
    try {
      const ev = new EventSource("/api/events");
      sseSource = ev;
      ev.onmessage = e => {
        try {
          const d = JSON.parse(e.data);
          const pct = d.total_steps > 0 ? Math.round((d.step / d.total_steps) * 100) : (d.status === "done" ? 100 : 0);
          if (d.seq > 0 || d.busy) {
            $("progBar").style.width = pct + "%";
            $("progPct").textContent = pct + "%";
            $("progLabel").textContent = d.message || (d.status + " " + d.step + "/" + d.total_steps);
          }
          if (!localRequestInFlight) {
            if (d.busy) {
              setBusy(true, d.status === "upscaling" ? "Remote upscale..." : "Remote render...");
            } else if (d.status === "done" || d.status === "error" || d.status === "idle") {
              setBusy(false, "Ready");
            }
          }
          handleRemoteGalleryUpdate(Number(d.gallery_rev || 0), d.latest_image || "");
          if (d.status === "done") {
            refreshTelemetry();
            refreshGallery(true);
          }
        } catch (_) {}
      };
      ev.onerror = () => {
        if (sseSource === ev) {
          try { ev.close(); } catch (_) {}
          sseSource = null;
          if (!sseRetryTimer) {
            sseRetryTimer = setTimeout(() => {
              sseRetryTimer = null;
              connectSse();
            }, 3000);
          }
        }
      };
    } catch (_) {}
  }
  connectSse();

  $("planBtn").onclick = async () => {
    const prompt = $("prompt").value.trim();
    if (!prompt) return;
    const r = await fetch("/v1/nb/plan", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({
        prompt, width: Number($("widthIn").value), height: Number($("heightIn").value)
      })
    });
    const p = await r.json();
    const box = $("planBox");
    box.style.display = "block";
    box.textContent =
      `NB Plan -> ${p.recommended_width}x${p.recommended_height} (${p.family}) | ` +
      `sampler=${p.recommended_sampler} steps=${p.recommended_steps} cfg=${p.recommended_cfg}` +
      (p.duo_detected ? " | Duo Regional Split Suggested" : "") +
      (p.hmb_hits && p.hmb_hits.length ? "\nHMB Recall: " + p.hmb_hits.map(h => h.concept).join(", ") : "");
    $("widthIn").value = p.recommended_width;
    $("heightIn").value = p.recommended_height;
    $("stepsIn").value = p.recommended_steps;
    $("cfgIn").value = p.recommended_cfg;
  };

  $("prewarmBtn").onclick = async () => {
    setBusy(true, "Prewarming...");
    try {
      const r = await fetch("/v1/haven/prewarm", {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"});
      const d = await r.json();
      $("progLabel").textContent = d.ok ? ("Prewarmed: " + d.model_name) : ("Prewarm failed: " + d.error);
      refreshTelemetry();
      refreshLists();
    } finally { setBusy(false, "Ready"); }
  };

  $("genBtn").onclick = async () => {
    const prompt = $("prompt").value.trim();
    if (!prompt) { $("progLabel").textContent = "Enter a prompt first."; return; }
    localRequestInFlight = true;
    setBusy(true, "Generating...");
    $("progBar").style.width = "4%";
    $("progPct").textContent = "4%";
    $("progLabel").textContent = "Dispatching to haven-diff-server...";

    const body = {
      prompt,
      negative_prompt: $("negPrompt").value.trim(),
      model: $("modelSel").value,
      loras: loraStack.length ? loraStack : ($("loraSel").value ? [{name: $("loraSel").value, strength: Number($("loraStr").value)}] : []),
      width: Number($("widthIn").value),
      height: Number($("heightIn").value),
      autocap: $("autocapChk").checked,
      sampler: $("samplerSel").value,
      steps: Number($("stepsIn").value),
      cfg_scale: Number($("cfgIn").value),
      seed: $("seedIn").value === "" ? -1 : Number($("seedIn").value),
    };
    if (initB64) {
      body.init_image_b64 = initB64;
      body.strength = Number($("strIn").value);
      if (maskB64) body.mask_b64 = maskB64;
    }
    if ($("regEnable").checked && $("regLeft").value.trim() && $("regRight").value.trim()) {
      body.regions = [
        {prompt: $("regLeft").value.trim(), x0: 0.0, y0: 0.0, x1: 0.5, y1: 1.0},
        {prompt: $("regRight").value.trim(), x0: 0.5, y0: 0.0, x1: 1.0, y1: 1.0}
      ];
    }

    try {
      const endpoint = body.regions ? "/v1/nb/generate" : "/v1/images/generations";
      const r = await fetch(endpoint, {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify(body)
      });
      const res = await r.json();
      if (!r.ok || res.error) {
        $("progLabel").textContent = "Error: " + (res.error || r.statusText);
      } else {
        const item = (res.data && res.data[0]) ? res.data[0] : res;
        const savedName = extractGalleryName(item.url);
        if (savedName) {
          lastKnownLatest = savedName;
          $("downloadBtn").download = savedName;
        }
        showImage(item.b64_json, `${res.width}x${res.height} · ${res.sampler} · ${fmtSec(res.elapsed_ms)} · seed ${res.seed}`, item.url);
        $("progBar").style.width = "100%";
        $("progPct").textContent = "100%";
        $("progLabel").textContent = `Complete in ${fmtSec(res.elapsed_ms)}`;
        refreshTelemetry();
        refreshLists();
      }
    } catch (err) {
      $("progLabel").textContent = "Network error: " + err.message;
    } finally {
      localRequestInFlight = false;
      setBusy(false, "Ready");
    }
  };

  $("upscaleBtn").onclick = async () => {
    if (!lastB64) return;
    localRequestInFlight = true;
    setBusy(true, "Upscaling...");
    try {
      const r = await fetch("/api/upscale", {
        method: "POST", headers: {"Content-Type": "application/json"},
        body: JSON.stringify({image_b64: lastB64, scale: 2.0, dehalo: true})
      });
      const res = await r.json();
      if (res.b64_json) {
        const savedName = extractGalleryName(res.url);
        if (savedName) {
          lastKnownLatest = savedName;
          $("downloadBtn").download = savedName;
        }
        showImage(res.b64_json, `Upscaled (${res.method}) · ${res.width}x${res.height} · ${fmtSec(res.elapsed_ms)}`, res.url);
        refreshTelemetry();
        refreshGallery(true);
      } else {
        $("progLabel").textContent = "Upscale failed: " + (res.error || "unknown");
      }
    } finally {
      localRequestInFlight = false;
      setBusy(false, "Ready");
    }
  };

  $("toImg2ImgBtn").onclick = () => {
    if (!lastB64) return;
    initB64 = lastB64;
    $("progLabel").textContent = "Loaded current output as img2img source";
  };

  $("refreshGalleryBtn").onclick = () => {
    refreshTelemetry();
    refreshGallery(true);
  };

  document.addEventListener("visibilitychange", () => {
    if (!document.hidden) {
      refreshTelemetry();
      refreshGallery(false);
    }
  });
  window.addEventListener("focus", () => {
    refreshTelemetry();
    refreshGallery(false);
  });

  // Fallback cross-client gallery sync (works even behind proxies or after sleep/wake)
  setInterval(() => {
    if (!document.hidden) refreshTelemetry();
  }, 3500);
  setInterval(() => {
    if (!document.hidden) refreshGallery(false);
  }, 15000);

  refreshTelemetry();
  refreshLists();
})();
</script>
</body>
</html>
)HDHTML";

    std::string html;
    html.reserve(sizeof(kPart1) + sizeof(kPart2) + sizeof(kPart3) + sizeof(kPart4));
    html.append(kPart1);
    html.append(kPart2);
    html.append(kPart3);
    html.append(kPart4);
    return html;
}

} // namespace haven_diff::webui
