const canvas = document.querySelector("#drawCanvas");
const ctx = canvas.getContext("2d", { willReadFrequently: true });
const previewCanvas = document.querySelector("#previewCanvas");
const previewCtx = previewCanvas.getContext("2d");
const answerEl = document.querySelector("#answer");
const confidenceEl = document.querySelector("#confidence");
const statusEl = document.querySelector("#modelStatus");
const barsEl = document.querySelector("#bars");
const brushSize = document.querySelector("#brushSize");
const clearButton = document.querySelector("#clearButton");
const undoButton = document.querySelector("#undoButton");
const drawModeButton = document.querySelector("#drawMode");
const eraseModeButton = document.querySelector("#eraseMode");

const SIZE = 28;
const CANVAS_SIZE = 300;

const normalizeCanvas = document.createElement("canvas");
normalizeCanvas.width = SIZE;
normalizeCanvas.height = SIZE;
const normalizeCtx = normalizeCanvas.getContext("2d", { willReadFrequently: true });

const rawModel = window.DIGIT_MODEL;
const model = rawModel
  ? {
      inputSize: rawModel.inputSize,
      hiddenSize: rawModel.hiddenSize,
      outputSize: rawModel.outputSize,
      w1: Float32Array.from(rawModel.w1),
      b1: Float32Array.from(rawModel.b1),
      w2: Float32Array.from(rawModel.w2),
      b2: Float32Array.from(rawModel.b2),
      training: rawModel.training,
    }
  : null;

let drawing = false;
let lastPoint = null;
let mode = "draw";
let undoStack = [];
let predictTimer = 0;

function makeRows() {
  const rows = [];
  for (let digit = 0; digit <= 9; digit += 1) {
    const row = document.createElement("div");
    row.className = "bar-row";
    row.innerHTML = `
      <span>${digit}</span>
      <span class="bar-track"><span class="bar-fill"></span></span>
      <span class="bar-value">0%</span>
    `;
    rows.push(row);
    barsEl.appendChild(row);
  }
  return rows;
}

const barRows = makeRows();

function clearCanvas() {
  ctx.save();
  ctx.fillStyle = "#ffffff";
  ctx.fillRect(0, 0, CANVAS_SIZE, CANVAS_SIZE);
  ctx.restore();
}

function saveUndoState() {
  undoStack.push(ctx.getImageData(0, 0, CANVAS_SIZE, CANVAS_SIZE));
  if (undoStack.length > 18) {
    undoStack.shift();
  }
}

function setMode(nextMode) {
  mode = nextMode;
  drawModeButton.classList.toggle("active", mode === "draw");
  eraseModeButton.classList.toggle("active", mode === "erase");
}

function pointerToCanvas(event) {
  const rect = canvas.getBoundingClientRect();
  const scaleX = CANVAS_SIZE / rect.width;
  const scaleY = CANVAS_SIZE / rect.height;
  return {
    x: (event.clientX - rect.left) * scaleX,
    y: (event.clientY - rect.top) * scaleY,
  };
}

function drawSegment(from, to) {
  ctx.save();
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  ctx.lineWidth = Number(brushSize.value);
  ctx.strokeStyle = mode === "draw" ? "#171a1c" : "#ffffff";
  ctx.globalCompositeOperation = "source-over";
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.stroke();
  ctx.restore();
}

function startDrawing(event) {
  event.preventDefault();
  saveUndoState();
  drawing = true;
  lastPoint = pointerToCanvas(event);
  drawSegment(lastPoint, lastPoint);
  canvas.setPointerCapture(event.pointerId);
  schedulePrediction(80);
}

function keepDrawing(event) {
  if (!drawing) return;
  event.preventDefault();
  const point = pointerToCanvas(event);
  drawSegment(lastPoint, point);
  lastPoint = point;
  schedulePrediction(120);
}

function stopDrawing(event) {
  if (!drawing) return;
  event.preventDefault();
  drawing = false;
  lastPoint = null;
  schedulePrediction(0);
}

function getInkArray(sourceCanvas) {
  const sourceCtx = sourceCanvas.getContext("2d", { willReadFrequently: true });
  const { width, height } = sourceCanvas;
  const pixels = sourceCtx.getImageData(0, 0, width, height).data;
  const ink = new Float32Array(width * height);
  let minX = width;
  let minY = height;
  let maxX = -1;
  let maxY = -1;
  let total = 0;

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const index = (y * width + x) * 4;
      const alpha = pixels[index + 3] / 255;
      const lum = (pixels[index] * 0.299 + pixels[index + 1] * 0.587 + pixels[index + 2] * 0.114) / 255;
      const value = Math.max(0, 1 - lum) * alpha;
      ink[y * width + x] = value;
      if (value > 0.08) {
        minX = Math.min(minX, x);
        minY = Math.min(minY, y);
        maxX = Math.max(maxX, x);
        maxY = Math.max(maxY, y);
        total += value;
      }
    }
  }

  return {
    width,
    height,
    ink,
    bbox: total > 0 ? { minX, minY, maxX, maxY } : null,
  };
}

function normalizeFromCanvas(sourceCanvas, drawPreview = false) {
  const extracted = getInkArray(sourceCanvas);
  if (!extracted.bbox) {
    if (drawPreview) drawPreviewGrid(new Float32Array(SIZE * SIZE));
    return { vector: new Float32Array(SIZE * SIZE), hasInk: false };
  }

  const { minX, minY, maxX, maxY } = extracted.bbox;
  const cropW = Math.max(1, maxX - minX + 1);
  const cropH = Math.max(1, maxY - minY + 1);
  const pad = Math.round(Math.max(cropW, cropH) * 0.18);
  const sx = Math.max(0, minX - pad);
  const sy = Math.max(0, minY - pad);
  const sw = Math.min(sourceCanvas.width - sx, cropW + pad * 2);
  const sh = Math.min(sourceCanvas.height - sy, cropH + pad * 2);

  normalizeCtx.setTransform(1, 0, 0, 1, 0, 0);
  normalizeCtx.fillStyle = "#ffffff";
  normalizeCtx.fillRect(0, 0, SIZE, SIZE);
  normalizeCtx.imageSmoothingEnabled = true;
  normalizeCtx.imageSmoothingQuality = "high";

  const fit = 20 / Math.max(sw, sh);
  const dw = sw * fit;
  const dh = sh * fit;
  const dx = Math.round((SIZE - dw) / 2);
  const dy = Math.round((SIZE - dh) / 2);
  normalizeCtx.drawImage(sourceCanvas, sx, sy, sw, sh, dx, dy, dw, dh);

  let vector = imageDataToVector(normalizeCtx.getImageData(0, 0, SIZE, SIZE));
  vector = centerMass(vector);
  vector = soften(vector);
  vector = unitVector(vector);

  if (drawPreview) drawPreviewGrid(vector);
  return { vector, hasInk: true };
}

function imageDataToVector(imageData) {
  const data = imageData.data;
  const vector = new Float32Array(SIZE * SIZE);
  for (let i = 0; i < vector.length; i += 1) {
    const index = i * 4;
    const lum = (data[index] * 0.299 + data[index + 1] * 0.587 + data[index + 2] * 0.114) / 255;
    vector[i] = Math.pow(Math.max(0, 1 - lum), 0.85);
  }
  return vector;
}

function centerMass(vector) {
  let mass = 0;
  let cx = 0;
  let cy = 0;
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const value = vector[y * SIZE + x];
      mass += value;
      cx += x * value;
      cy += y * value;
    }
  }
  if (mass <= 0) return vector;

  const shiftX = Math.round(SIZE / 2 - cx / mass);
  const shiftY = Math.round(SIZE / 2 - cy / mass);
  const shifted = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const nx = x + shiftX;
      const ny = y + shiftY;
      if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) {
        shifted[ny * SIZE + nx] = vector[y * SIZE + x];
      }
    }
  }
  return shifted;
}

function soften(vector) {
  const output = new Float32Array(SIZE * SIZE);
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      let sum = vector[y * SIZE + x] * 4;
      for (let oy = -1; oy <= 1; oy += 1) {
        for (let ox = -1; ox <= 1; ox += 1) {
          if (ox === 0 && oy === 0) continue;
          const nx = x + ox;
          const ny = y + oy;
          if (nx >= 0 && nx < SIZE && ny >= 0 && ny < SIZE) {
            sum += vector[ny * SIZE + nx];
          }
        }
      }
      output[y * SIZE + x] = Math.min(1, sum / 12);
    }
  }
  return output;
}

function unitVector(vector) {
  let norm = 0;
  for (let i = 0; i < vector.length; i += 1) {
    norm += vector[i] * vector[i];
  }
  norm = Math.sqrt(norm) || 1;
  for (let i = 0; i < vector.length; i += 1) {
    vector[i] /= norm;
  }
  return vector;
}

function drawPreviewGrid(vector) {
  previewCtx.fillStyle = "#ffffff";
  previewCtx.fillRect(0, 0, previewCanvas.width, previewCanvas.height);
  const cell = previewCanvas.width / SIZE;
  for (let y = 0; y < SIZE; y += 1) {
    for (let x = 0; x < SIZE; x += 1) {
      const value = Math.min(1, vector[y * SIZE + x] * 3.2);
      if (value <= 0.02) continue;
      previewCtx.fillStyle = `rgba(32, 33, 36, ${value})`;
      previewCtx.fillRect(Math.floor(x * cell), Math.floor(y * cell), Math.ceil(cell), Math.ceil(cell));
    }
  }
}

function predict(vector) {
  const hidden = new Float32Array(model.hiddenSize);
  for (let h = 0; h < model.hiddenSize; h += 1) {
    let sum = model.b1[h];
    for (let i = 0; i < model.inputSize; i += 1) {
      sum += vector[i] * model.w1[i * model.hiddenSize + h];
    }
    hidden[h] = Math.max(0, sum);
  }

  const logits = new Float32Array(model.outputSize);
  let maxLogit = -Infinity;
  for (let digit = 0; digit < model.outputSize; digit += 1) {
    let sum = model.b2[digit];
    for (let h = 0; h < model.hiddenSize; h += 1) {
      sum += hidden[h] * model.w2[h * model.outputSize + digit];
    }
    logits[digit] = sum;
    maxLogit = Math.max(maxLogit, sum);
  }

  let total = 0;
  const probabilities = new Float32Array(model.outputSize);
  for (let digit = 0; digit < model.outputSize; digit += 1) {
    const value = Math.exp(logits[digit] - maxLogit);
    probabilities[digit] = value;
    total += value;
  }

  return Array.from(probabilities, (value, digit) => ({
    digit,
    probability: value / total,
  }));
}

function updateResult(prediction, hasInk) {
  if (!hasInk || !model) {
    answerEl.textContent = "?";
    confidenceEl.textContent = "0%";
    barRows.forEach((row) => {
      row.querySelector(".bar-fill").style.width = "0%";
      row.querySelector(".bar-value").textContent = "0%";
    });
    return;
  }

  const sorted = [...prediction].sort((a, b) => b.probability - a.probability);
  const winner = sorted[0];
  answerEl.textContent = String(winner.digit);
  confidenceEl.textContent = `${Math.round(winner.probability * 100)}%`;

  for (const item of prediction) {
    const row = barRows[item.digit];
    const percent = Math.round(item.probability * 100);
    row.querySelector(".bar-fill").style.width = `${percent}%`;
    row.querySelector(".bar-value").textContent = `${percent}%`;
  }
}

function runPrediction() {
  const { vector, hasInk } = normalizeFromCanvas(canvas, true);
  if (!model || !hasInk) {
    updateResult([], hasInk);
    return;
  }
  updateResult(predict(vector), hasInk);
}

function schedulePrediction(delay) {
  window.clearTimeout(predictTimer);
  predictTimer = window.setTimeout(runPrediction, delay);
}

function resetAll() {
  saveUndoState();
  clearCanvas();
  schedulePrediction(0);
}

function undo() {
  const previous = undoStack.pop();
  if (!previous) return;
  ctx.putImageData(previous, 0, 0);
  schedulePrediction(0);
}

function setModelStatus() {
  if (!model) {
    statusEl.textContent = "нет model.js";
    statusEl.classList.remove("ready");
    return;
  }
  const validation = Math.round((model.training?.validationAccuracy || 0) * 1000) / 10;
  statusEl.textContent = "Python модель";
  statusEl.title = `Обучение на Python: validation ${validation}%`;
  statusEl.classList.add("ready");
}

function boot() {
  clearCanvas();
  drawPreviewGrid(new Float32Array(SIZE * SIZE));
  setModelStatus();

  canvas.addEventListener("pointerdown", startDrawing);
  canvas.addEventListener("pointermove", keepDrawing);
  canvas.addEventListener("pointerup", stopDrawing);
  canvas.addEventListener("pointercancel", stopDrawing);
  canvas.addEventListener("pointerleave", stopDrawing);

  clearButton.addEventListener("click", resetAll);
  undoButton.addEventListener("click", undo);
  drawModeButton.addEventListener("click", () => setMode("draw"));
  eraseModeButton.addEventListener("click", () => setMode("erase"));
  brushSize.addEventListener("input", () => canvas.style.setProperty("--brush", brushSize.value));

  schedulePrediction(0);
}

boot();
