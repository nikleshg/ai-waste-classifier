import { SIZE, softmax, toTensor } from "./preprocess.js";

const $ = (id) => document.getElementById(id);
const canvas = $("photo");
const ctx = canvas.getContext("2d");
const ort = globalThis.ort;
const MAX_SIDE = 1024;

let session;
let meta;
let photo = null; // offscreen canvas holding the current image
let cams = null; // Float32Array, classes x 7 x 7
let shown = 0; // class whose heatmap is drawn
let job = 0; // ignores results from a superseded photo

function heatColor(v) {
  const channel = (c) => Math.max(0, Math.min(1, 1.5 - Math.abs(4 * v - c))) * 255;
  return [channel(3), channel(2), channel(1)];
}

function heatLayer(cam) {
  const side = Math.sqrt(cam.length);
  const peak = Math.max(...cam) || 1;
  const small = new OffscreenCanvas(side, side);
  const image = new ImageData(side, side);
  cam.forEach((value, i) => {
    const v = value / peak;
    image.data.set([...heatColor(v), v * 255], i * 4);
  });
  small.getContext("2d").putImageData(image, 0, 0);
  return small;
}

function draw() {
  if (!photo) return;
  canvas.width = photo.width;
  canvas.height = photo.height;
  ctx.drawImage(photo, 0, 0);
  if (!cams) return;
  const cells = cams.length / meta.classes.length;
  ctx.globalAlpha = Number($("heat").value) / 100;
  ctx.imageSmoothingQuality = "high";
  ctx.drawImage(heatLayer(cams.slice(shown * cells, (shown + 1) * cells)), 0, 0, photo.width, photo.height);
  ctx.globalAlpha = 1;
}

function select(index) {
  shown = index;
  for (const button of $("bars").querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.index) === index));
  }
  draw();
}

function showResult(probs, millis) {
  const order = probs.map((_, i) => i).sort((a, b) => probs[b] - probs[a]);
  const top = order[0];
  const unsure = probs[top] < meta.unsureBelow;
  $("verdict").textContent = `${unsure ? "Probably " : ""}${meta.classes[top]}`;
  $("verdict").hidden = false;
  $("note").textContent = "Low confidence. Try one object on a plain background.";
  $("note").hidden = !unsure;
  $("status").textContent = `Classified on your device in ${Math.round(millis)} ms`;
  $("hint").hidden = false;
  $("bars").replaceChildren(
    ...order.map((i) => {
      const item = document.createElement("li");
      const button = document.createElement("button");
      button.type = "button";
      button.dataset.index = i;
      const pct = (probs[i] * 100).toFixed(1);
      button.innerHTML = `<span>${meta.classes[i]}</span><span class="track"><span class="fill" style="width:${pct}%"></span></span><span class="pct">${pct}%</span>`;
      button.addEventListener("click", () => select(i));
      item.append(button);
      return item;
    }),
  );
  select(top);
}

async function classify(source) {
  const current = ++job;
  try {
    const bitmap = await createImageBitmap(source, { imageOrientation: "from-image" });
    const scale = Math.min(1, MAX_SIDE / Math.max(bitmap.width, bitmap.height));
    const next = new OffscreenCanvas(Math.round(bitmap.width * scale), Math.round(bitmap.height * scale));
    const nextCtx = next.getContext("2d", { willReadFrequently: true });
    nextCtx.fillStyle = "#fff"; // transparent PNGs would otherwise turn black
    nextCtx.fillRect(0, 0, next.width, next.height);
    nextCtx.drawImage(bitmap, 0, 0, next.width, next.height);
    if (current !== job) return;
    photo = next;
    cams = null;
    $("empty").hidden = true;
    $("viewer").classList.add("has-photo");
    draw();
    $("status").textContent = "Classifying…";

    const { data } = nextCtx.getImageData(0, 0, next.width, next.height);
    const input = new ort.Tensor("float32", toTensor(data, next.width, next.height), [1, 3, SIZE, SIZE]);
    const started = performance.now();
    const output = await session.run({ image: input });
    if (current !== job) return;
    cams = output.cams.data;
    showResult(softmax(output.logits.data), performance.now() - started);
  } catch (error) {
    console.error(error);
    $("status").textContent = "Couldn't read that file. Try a JPG or PNG photo.";
  }
}

function addExamples() {
  for (const { file, label } of meta.examples) {
    const item = document.createElement("li");
    const button = document.createElement("button");
    button.type = "button";
    const img = Object.assign(new Image(), { src: `examples/${file}`, alt: `Example: ${label}`, loading: "lazy" });
    button.append(img);
    button.addEventListener("click", async () => classify(await (await fetch(img.src)).blob()));
    item.append(button);
    $("examples").append(item);
  }
}

function showFacts() {
  const m = meta.metrics;
  const rows = [
    [`Test accuracy, TrashNet (${m.testN} photos)`, `${(m.testAccuracy * 100).toFixed(1)}%`],
    [`Real landfill photos, RealWaste (${m.realN})`, `${(m.realAccuracy * 100).toFixed(1)}%`],
    ["Model download", `${m.modelMb} MB`],
  ];
  $("facts").replaceChildren(
    ...rows.map(([term, value]) => {
      const group = document.createElement("div");
      group.append(Object.assign(document.createElement("dt"), { textContent: term }));
      group.append(Object.assign(document.createElement("dd"), { textContent: value }));
      return group;
    }),
  );
}

function listen() {
  for (const id of ["file", "camera"]) {
    $(id).addEventListener("change", (e) => e.target.files[0] && classify(e.target.files[0]));
  }
  $("heat").addEventListener("input", draw);
  const viewer = $("viewer");
  for (const type of ["dragenter", "dragover", "dragleave", "drop"]) {
    viewer.addEventListener(type, (e) => {
      e.preventDefault();
      viewer.classList.toggle("dragging", type === "dragenter" || type === "dragover");
      if (type === "drop" && e.dataTransfer.files[0]) classify(e.dataTransfer.files[0]);
    });
  }
  window.addEventListener("paste", (e) => {
    const file = e.clipboardData.files[0];
    if (file) classify(file);
  });
}

async function start() {
  try {
    meta = await (await fetch("model/meta.json")).json();
    addExamples();
    showFacts();
    ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
    ort.env.wasm.numThreads = 1; // GitHub Pages can't send the headers threads need
    session = await ort.InferenceSession.create("model/waste-int8.onnx");
    listen();
    $("status").textContent = "Ready. Choose a photo or an example.";
    const first = $("examples").querySelector("button");
    if (first) first.click();
  } catch (error) {
    console.error(error);
    $("status").textContent = "The model couldn't load. Check your connection and reload.";
  }
}

start();
