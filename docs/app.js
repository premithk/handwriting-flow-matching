/**
 * 100% Client-Side Conditional Flow Matching Handwriting Generator
 * Powered by ONNX Runtime Web (WebGPU with automatic WASM fallback).
 */

const ALPHABET = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";
const PAD_TOKEN = 0;
const NULL_TOKEN = 1;
const CHAR_TO_ID = {};
for (let i = 0; i < ALPHABET.length; i++) {
  CHAR_TO_ID[ALPHABET[i]] = i + 2;
}

const IMG_SIZE = 48;
const X_HEIGHT_CHARS = new Set("acemnorsuvwxz".split(""));
const DESCENDER_CHARS = new Set("gjpqy".split(""));
const ASCENDER_CHARS = new Set("bdfhklt".split(""));

let session = null;
let typoStats = {};
let goodBigrams = new Set();
let refXHeight = 70.0;
let activeBackend = "wasm";
let currentSeed = 42;
let inkRGB = [24, 34, 66];
let isGenerating = false;

// UI elements
const badgeEl = document.getElementById("backend-badge");
const textInput = document.getElementById("text-input");
const stepsSlider = document.getElementById("steps-slider");
const stepsVal = document.getElementById("steps-val");
const cfgSlider = document.getElementById("cfg-slider");
const cfgVal = document.getElementById("cfg-val");
const linedToggle = document.getElementById("lined-toggle");
const generateBtn = document.getElementById("generate-btn");
const reseedBtn = document.getElementById("reseed-btn");
const downloadBtn = document.getElementById("download-btn");
const progressFill = document.getElementById("progress-fill");
const statusText = document.getElementById("status-text");
const canvas = document.getElementById("paper-canvas");
const ctx = canvas.getContext("2d");

// Deterministic PRNG (Mulberry32) + Box-Muller Gaussian
function createRng(seed) {
  let s = seed >>> 0;
  return function () {
    s += 0x6d2b79f5;
    let t = Math.imul(s ^ (s >>> 15), 1 | s);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

function setProgress(pct, msg) {
  progressFill.style.width = `${Math.max(0, Math.min(100, pct))}%`;
  statusText.textContent = msg;
}

function yieldFrame() {
  return new Promise((resolve) => requestAnimationFrame(() => resolve()));
}

function encodeLabel(label) {
  const c0 = CHAR_TO_ID[label[0]] ?? PAD_TOKEN;
  const c1 = label.length > 1 ? (CHAR_TO_ID[label[1]] ?? PAD_TOKEN) : PAD_TOKEN;
  return [c0, c1];
}

function tokenizeWord(word) {
  const tokens = [];
  let i = 0;
  while (i < word.length) {
    if (i + 2 <= word.length && goodBigrams.has(word.slice(i, i + 2))) {
      tokens.push(word.slice(i, i + 2));
      i += 2;
    } else {
      tokens.push(word[i]);
      i += 1;
    }
  }
  return tokens;
}

function mapForModel(tok) {
  if (tok === "I") return "l";
  if (tok.length <= 2 && [...tok].every((c) => c in CHAR_TO_ID)) return tok;
  return null;
}

function targetHeightRatio(origTok) {
  if (origTok === "I") return 1.65;
  if (origTok in typoStats) {
    const r = typoStats[origTok].median_h / refXHeight;
    return Math.max(0.75, Math.min(2.35, r));
  }
  if (origTok.length === 1) {
    if (origTok >= "A" && origTok <= "Z") return 1.65;
    if (ASCENDER_CHARS.has(origTok) || DESCENDER_CHARS.has(origTok)) return 1.55;
    return 1.0;
  }
  return 1.25;
}

function descenderFraction(origTok) {
  const chars = [...origTok];
  const hasDesc = chars.some((c) => DESCENDER_CHARS.has(c));
  const hasAsc = chars.some((c) => ASCENDER_CHARS.has(c) || (c >= "A" && c <= "Z"));
  if (hasDesc && hasAsc) return 0.28;
  if (hasDesc) return 0.36;
  return 0.0;
}

// Run batched Euler ODE with Classifier-Free Guidance on ONNX Runtime Web
async function sampleBatch(modelTokens, steps, cfgScale, rng, onChunkStep) {
  const B = modelTokens.length;
  const pixPerImg = IMG_SIZE * IMG_SIZE;
  const x = new Float32Array(B * pixPerImg);
  for (let i = 0; i < x.length; i++) x[i] = randn(rng);

  // Double batch for CFG: [cond_0..B-1, uncond_0..B-1]
  const tokData = new BigInt64Array(2 * B * 2);
  for (let i = 0; i < B; i++) {
    const [t0, t1] = encodeLabel(modelTokens[i]);
    tokData[i * 2] = BigInt(t0);
    tokData[i * 2 + 1] = BigInt(t1);
    tokData[(B + i) * 2] = BigInt(NULL_TOKEN);
    tokData[(B + i) * 2 + 1] = BigInt(PAD_TOKEN);
  }
  const tokTensor = new ort.Tensor("int64", tokData, [2 * B, 2]);
  const xCat = new Float32Array(2 * B * pixPerImg);
  const tData = new Float32Array(2 * B);
  const dt = 1.0 / steps;

  for (let s = 0; s < steps; s++) {
    const tVal = s / steps;
    tData.fill(tVal);
    xCat.set(x, 0);
    xCat.set(x, B * pixPerImg);

    const feeds = {
      x: new ort.Tensor("float32", xCat, [2 * B, 1, IMG_SIZE, IMG_SIZE]),
      t: new ort.Tensor("float32", tData, [2 * B]),
      tokens: tokTensor,
    };

    const results = await session.run(feeds);
    const vOut = results.velocity.data;

    const offset = B * pixPerImg;
    for (let i = 0; i < offset; i++) {
      const vCond = vOut[i];
      const vUncond = vOut[offset + i];
      const vCfg = vUncond + cfgScale * (vCond - vUncond);
      x[i] += dt * vCfg;
    }

    if (onChunkStep) onChunkStep(s + 1, steps);
    if ((s + 1) % 2 === 0 || s === steps - 1) await yieldFrame();
  }

  // Convert [-1, 1] -> Uint8Array [0..255] per glyph
  const glyphs = [];
  for (let i = 0; i < B; i++) {
    const arr = new Uint8Array(pixPerImg);
    const base = i * pixPerImg;
    for (let j = 0; j < pixPerImg; j++) {
      const clamped = Math.max(-1, Math.min(1, x[base + j]));
      arr[j] = Math.round((clamped + 1.0) * 127.5);
    }
    glyphs.push(arr);
  }
  return glyphs;
}

function extractInkSprite(glyphGray, targetH, rng) {
  // Compute tight ink bounding box
  let y0 = IMG_SIZE, y1 = 0, x0 = IMG_SIZE, x1 = 0;
  const alpha = new Float32Array(IMG_SIZE * IMG_SIZE);
  let hasInk = false;
  for (let y = 0; y < IMG_SIZE; y++) {
    for (let x = 0; x < IMG_SIZE; x++) {
      const val = Math.max(0, Math.min(1, (230.0 - glyphGray[y * IMG_SIZE + x]) / 175.0));
      const a = val < 0.16 ? 0 : val;
      alpha[y * IMG_SIZE + x] = a;
      if (a > 0) {
        hasInk = true;
        if (y < y0) y0 = y;
        if (y > y1) y1 = y;
        if (x < x0) x0 = x;
        if (x > x1) x1 = x;
      }
    }
  }
  if (!hasInk) return null;

  y0 = Math.max(0, y0 - 1);
  y1 = Math.min(IMG_SIZE - 1, y1 + 1);
  x0 = Math.max(0, x0 - 1);
  x1 = Math.min(IMG_SIZE - 1, x1 + 1);

  const cw = x1 - x0 + 1;
  const ch = y1 - y0 + 1;

  // Put cropped ink onto an offscreen canvas with current inkRGB
  const off = document.createElement("canvas");
  off.width = cw;
  off.height = ch;
  const octx = off.getContext("2d");
  const imgData = octx.createImageData(cw, ch);
  for (let y = 0; y < ch; y++) {
    for (let x = 0; x < cw; x++) {
      const a = alpha[(y0 + y) * IMG_SIZE + (x0 + x)];
      const idx = (y * cw + x) * 4;
      imgData.data[idx] = inkRGB[0];
      imgData.data[idx + 1] = inkRGB[1];
      imgData.data[idx + 2] = inkRGB[2];
      imgData.data[idx + 3] = Math.round(a * 235);
    }
  }
  octx.putImageData(imgData, 0, 0);

  const scale = targetH / Math.max(ch, 1);
  const nw = Math.max(4, Math.round(cw * scale));
  const nh = Math.max(4, Math.round(ch * scale));
  return { canvas: off, w: nw, h: nh, advance: nw + (1.5 + rng() * 3.0) };
}

function drawPunctuationSprite(ch, xHeight, rng) {
  const s = Math.max(14, Math.round(xHeight));
  const off = document.createElement("canvas");
  off.width = s;
  off.height = Math.round(s * 1.6);
  const octx = off.getContext("2d");
  octx.strokeStyle = `rgba(${inkRGB[0]},${inkRGB[1]},${inkRGB[2]},0.9)`;
  octx.fillStyle = `rgba(${inkRGB[0]},${inkRGB[1]},${inkRGB[2]},0.9)`;
  octx.lineWidth = Math.max(2, xHeight * 0.1);
  octx.lineCap = "round";

  const cx = s / 2;
  let drop = 0;
  let w = s * 0.45;

  if (ch === ".") {
    octx.beginPath();
    octx.arc(cx, s * 1.15, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.fill();
  } else if (ch === ",") {
    octx.beginPath();
    octx.arc(cx, s * 1.1, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.fill();
    octx.beginPath();
    octx.moveTo(cx + 1, s * 1.15);
    octx.lineTo(cx - 3, s * 1.45);
    octx.stroke();
    drop = xHeight * 0.22;
  } else if (ch === "!") {
    octx.beginPath();
    octx.moveTo(cx + (rng() - 0.5) * 2, s * 0.15);
    octx.lineTo(cx, s * 0.95);
    octx.stroke();
    octx.beginPath();
    octx.arc(cx, s * 1.18, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.fill();
  } else if (ch === "?") {
    octx.beginPath();
    octx.arc(cx, s * 0.4, s * 0.22, Math.PI * 1.1, Math.PI * 0.35);
    octx.lineTo(cx, s * 0.92);
    octx.stroke();
    octx.beginPath();
    octx.arc(cx, s * 1.18, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.fill();
    w = s * 0.65;
  } else if (ch === "-") {
    octx.beginPath();
    octx.moveTo(s * 0.18, s * 0.85);
    octx.lineTo(s * 0.82, s * 0.83);
    octx.stroke();
    w = s * 0.7;
  } else if (ch === "'") {
    octx.beginPath();
    octx.moveTo(cx + 1, s * 0.15);
    octx.lineTo(cx - 1, s * 0.42);
    octx.stroke();
    w = s * 0.32;
  } else if (ch === ":") {
    octx.beginPath();
    octx.arc(cx, s * 0.65, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.arc(cx, s * 1.15, Math.max(2, xHeight * 0.08), 0, Math.PI * 2);
    octx.fill();
  } else {
    return null;
  }
  return { canvas: off, w: s, h: off.height, drop: drop + xHeight * 0.32, advance: w + 3 };
}

async function generateHandwriting() {
  if (!session || isGenerating) return;
  const text = textInput.value.trim();
  if (!text) return;

  isGenerating = true;
  generateBtn.disabled = true;
  reseedBtn.disabled = true;
  downloadBtn.disabled = true;

  const t0 = performance.now();
  const steps = parseInt(stepsSlider.value, 10);
  const cfgScale = parseFloat(cfgSlider.value);
  const rng = createRng(currentSeed);

  try {
    // 1. Parse paragraphs -> tokens
    const paragraphs = text.split("\n");
    const plan = [];
    const allModelTokens = [];

    for (const para of paragraphs) {
      if (!para.trim()) {
        plan.push([]);
        continue;
      }
      const rawWords = para.split(" ");
      const paraTokens = [];
      for (let wi = 0; wi < rawWords.length; wi++) {
        let buf = "";
        for (const ch of rawWords[wi]) {
          if (/[a-zA-Z]/.test(ch)) {
            buf += ch;
          } else {
            if (buf) {
              for (const t of tokenizeWord(buf)) {
                const mt = mapForModel(t);
                paraTokens.push([t, mt]);
                if (mt) allModelTokens.push(mt);
              }
              buf = "";
            }
            paraTokens.push([ch, null]);
          }
        }
        if (buf) {
          for (const t of tokenizeWord(buf)) {
            const mt = mapForModel(t);
            paraTokens.push([t, mt]);
            if (mt) allModelTokens.push(mt);
          }
        }
        if (wi < rawWords.length - 1) paraTokens.push([" ", null]);
      }
      plan.push(paraTokens);
    }

    // 2. Run ODE sampling (large single batch on WebGPU, smaller chunks on WASM)
    const CHUNK = activeBackend === "webgpu" ? 64 : 16;
    const allGlyphs = [];
    const totalChunks = Math.max(1, Math.ceil(allModelTokens.length / CHUNK));

    for (let c = 0; c < allModelTokens.length; c += CHUNK) {
      const chunkIdx = Math.floor(c / CHUNK);
      const slice = allModelTokens.slice(c, c + CHUNK);
      const batchGlyphs = await sampleBatch(slice, steps, cfgScale, rng, (s, tot) => {
        const pct = ((chunkIdx + s / tot) / totalChunks) * 100;
        setProgress(
          pct,
          `Sampling ${allModelTokens.length} glyphs (${activeBackend.toUpperCase()}) — Batch ${chunkIdx + 1}/${totalChunks}, Step ${s}/${tot}`
        );
      });
      allGlyphs.push(...batchGlyphs);
    }

    // 3. Layout words onto lined notebook paper
    const W = 960;
    const xHeight = 27.0;
    const lineSpacing = 74.0;
    const marginX = 82;
    const marginTop = 82;
    const maxLineW = W - 2 * marginX;
    const spaceW = xHeight * 0.85;

    let glyphIdx = 0;
    const wrappedLines = [];

    for (const paraTokens of plan) {
      if (paraTokens.length === 0) {
        wrappedLines.push([]);
        continue;
      }
      const wordsSprites = [];
      let curWord = [];

      for (const [origTok, modelTok] of paraTokens) {
        if (origTok === " ") {
          if (curWord.length) {
            wordsSprites.push(curWord);
            curWord = [];
          }
          continue;
        }
        if (modelTok) {
          const raw = allGlyphs[glyphIdx++];
          const th = xHeight * targetHeightRatio(origTok) * (0.94 + rng() * 0.12);
          const sp = extractInkSprite(raw, th, rng);
          if (sp) {
            sp.drop = sp.h * descenderFraction(origTok) + (rng() - 0.5) * 3.0;
            curWord.push(sp);
          }
        } else {
          const sp = drawPunctuationSprite(origTok, xHeight, rng);
          if (sp) curWord.push(sp);
        }
      }
      if (curWord.length) wordsSprites.push(curWord);

      let line = [];
      let curX = 0;
      for (const wSprites of wordsSprites) {
        const wWidth = wSprites.reduce((acc, s) => acc + s.advance, 0);
        if (curX > 0 && curX + spaceW + wWidth > maxLineW) {
          wrappedLines.push(line);
          line = [];
          curX = 0;
        }
        if (curX > 0) {
          const sp = spaceW * (0.85 + rng() * 0.3);
          line.push({ space: true, advance: sp });
          curX += sp;
        }
        for (const sp of wSprites) {
          line.push(sp);
          curX += sp.advance;
        }
      }
      if (line.length) wrappedLines.push(line);
    }

    // 4. Render paper canvas
    const nLines = Math.max(wrappedLines.length, 3);
    const H = Math.round(marginTop + nLines * lineSpacing + 64);
    canvas.width = W;
    canvas.height = H;

    // Cream notebook background
    ctx.fillStyle = "#faf7f0";
    ctx.fillRect(0, 0, W, H);

    // Subtle paper grain
    const imgData = ctx.getImageData(0, 0, W, H);
    const d = imgData.data;
    for (let i = 0; i < d.length; i += 4) {
      const n = (rng() - 0.5) * 5;
      d[i] = Math.max(0, Math.min(255, d[i] + n));
      d[i + 1] = Math.max(0, Math.min(255, d[i + 1] + n));
      d[i + 2] = Math.max(0, Math.min(255, d[i + 2] + n));
    }
    ctx.putImageData(imgData, 0, 0);

    if (linedToggle.checked) {
      // Horizontal blue ruled lines
      ctx.fillStyle = "rgba(145, 185, 232, 0.42)";
      for (let i = 0; i <= nLines; i++) {
        const y = Math.round(marginTop + i * lineSpacing);
        if (y >= 0 && y < H) ctx.fillRect(0, y, W, 1.5);
      }
      // Red margin line
      ctx.fillStyle = "rgba(225, 125, 130, 0.40)";
      ctx.fillRect(marginX - 24, 0, 1.5, H);
    }

    // Stamp glyphs with organic baseline wave
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";

    for (let li = 0; li < wrappedLines.length; li++) {
      const baseY = marginTop + li * lineSpacing - 3;
      let curX = marginX + (rng() - 0.5) * 6;
      const phase = rng() * Math.PI * 2;

      for (const item of wrappedLines[li]) {
        if (item.space) {
          curX += item.advance;
          continue;
        }
        const wave = 1.6 * Math.sin(curX / 140.0 + phase);
        const y0 = Math.round(baseY - item.h + item.drop + wave);
        ctx.drawImage(item.canvas, Math.round(curX), y0, item.w, item.h);
        curX += item.advance;
      }
    }

    const elapsed = ((performance.now() - t0) / 1000).toFixed(2);
    setProgress(
      100,
      `Generated ${allModelTokens.length} glyphs in ${elapsed}s using ${activeBackend.toUpperCase()} (seed ${currentSeed})`
    );
    downloadBtn.disabled = false;
  } catch (err) {
    console.error(err);
    setProgress(0, `Error: ${err.message}`);
  } finally {
    isGenerating = false;
    generateBtn.disabled = false;
    reseedBtn.disabled = false;
  }
}

async function init() {
  try {
    setProgress(15, "Fetching typographic stats...");
    const statsRes = await fetch("assets/typo_stats.json");
    typoStats = await statsRes.json();
    goodBigrams = new Set(
      Object.entries(typoStats)
        .filter(([k, v]) => k.length === 2 && v.count >= 4)
        .map(([k]) => k)
    );
    const xhs = [...X_HEIGHT_CHARS].filter((c) => c in typoStats).map((c) => typoStats[c].median_h);
    xhs.sort((a, b) => a - b);
    refXHeight = xhs.length ? xhs[Math.floor(xhs.length / 2)] : 70.0;

    setProgress(35, "Downloading 6.96 MB ONNX Flow Matching model...");
    const modelRes = await fetch("assets/flow_matching.onnx");
    const modelBuf = await modelRes.arrayBuffer();

    setProgress(75, "Compiling inference session (WebGPU / WASM)...");
    // Try WebGPU first for blazing-fast GPU inference, fall back cleanly to WASM
    try {
      if ("gpu" in navigator) {
        session = await ort.InferenceSession.create(modelBuf, {
          executionProviders: ["webgpu"],
          graphOptimizationLevel: "all",
        });
        activeBackend = "webgpu";
      } else {
        throw new Error("WebGPU unavailable");
      }
    } catch {
      session = await ort.InferenceSession.create(modelBuf, {
        executionProviders: ["wasm"],
        graphOptimizationLevel: "all",
      });
      activeBackend = "wasm";
    }

    badgeEl.textContent = `Ready · ${activeBackend.toUpperCase()} (6.96 MB)`;
    badgeEl.className = "badge badge-ready";
    generateBtn.disabled = false;
    reseedBtn.disabled = false;
    setProgress(100, `Model loaded on ${activeBackend.toUpperCase()}! Generating initial sample...`);

    await generateHandwriting();
  } catch (err) {
    console.error(err);
    badgeEl.textContent = "Failed to load model";
    badgeEl.className = "badge badge-error";
    setProgress(0, `Load error: ${err.message}`);
  }
}

// Event listeners
stepsSlider.addEventListener("input", () => (stepsVal.textContent = stepsSlider.value));
cfgSlider.addEventListener("input", () => (cfgVal.textContent = parseFloat(cfgSlider.value).toFixed(1)));

document.querySelectorAll(".chip").forEach((btn) => {
  btn.addEventListener("click", () => {
    textInput.value = btn.dataset.text;
    generateHandwriting();
  });
});

document.querySelectorAll(".swatch").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".swatch").forEach((b) => b.classList.remove("active"));
    btn.classList.add("active");
    inkRGB = btn.dataset.rgb.split(",").map(Number);
    if (!isGenerating && session) generateHandwriting();
  });
});

linedToggle.addEventListener("change", () => {
  if (!isGenerating && session) generateHandwriting();
});

generateBtn.addEventListener("click", () => generateHandwriting());
reseedBtn.addEventListener("click", () => {
  currentSeed = Math.floor(Math.random() * 100000);
  generateHandwriting();
});

downloadBtn.addEventListener("click", () => {
  const link = document.createElement("a");
  link.download = `my_handwriting_seed_${currentSeed}.png`;
  link.href = canvas.toDataURL("image/png");
  link.click();
});

init();
