const elements = Object.fromEntries([
  "connection", "connection-text", "clock", "reconnect", "sample-id", "sample-image", "run",
  "samples", "sample-count", "true-label", "prediction", "result-status", "agreement",
  "results", "scalar-cycles", "epv-cycles", "scalar-bar", "epv-bar", "speedup",
  "speedup-label", "autotile-row", "autotile-cycles", "autotile-bar", "autotile-layers", "elapsed",
  "upload-controls", "upload", "compare-option", "compare", "input-preview", "input-pixels", "input-size",
  "prediction-check",
  "scalar-row", "epv-row", "speedup-block", "class-scores", "scores",
].map(id => [id, document.getElementById(id)]));

const formatCount = new Intl.NumberFormat("zh-CN");
const formatIndex = index => String(index).padStart(2, "0");
let samples = [];
let classes = [];
let selected = null;
let uploadUrl = null;
let connected = false;
let running = false;

function setStatus(text, error = false) {
  elements["result-status"].textContent = text;
  elements["result-status"].classList.toggle("error", error);
}

function updateControls() {
  elements.run.disabled = !connected || running || selected === null;
  elements.run.textContent = running ? "实板推理中…" : "运行实板推理";
  elements.results.setAttribute("aria-busy", String(running));
  elements.upload.disabled = running;
  elements.compare.disabled = running;
  for (const button of elements.samples.querySelectorAll("button")) {
    button.disabled = running;
  }
}

function resetResults() {
  for (const key of ["prediction", "scalar-cycles", "epv-cycles", "speedup"]) {
    elements[key].textContent = "—";
  }
  elements["scalar-bar"].style.width = "0%";
  elements["epv-bar"].style.width = "0%";
  elements["autotile-row"].hidden = true;
  elements["input-preview"].hidden = true;
  elements["class-scores"].hidden = true;
  elements["scalar-row"].hidden = Boolean(selected?.file && !elements.compare.checked);
  elements["epv-row"].hidden = elements["scalar-row"].hidden;
  elements["speedup-block"].hidden = elements["scalar-row"].hidden;
  elements.elapsed.textContent = "";
  elements["prediction-check"].textContent = "";
  elements.agreement.textContent = "等待实板结果";
  elements.agreement.className = "";
}

function selectSample(sample) {
  if (uploadUrl) {
    URL.revokeObjectURL(uploadUrl);
    uploadUrl = null;
  }
  elements.upload.value = "";
  elements["compare-option"].hidden = true;
  selected = sample;
  const label = classes[sample.label];
  elements["sample-id"].textContent = `样本 ${formatIndex(sample.index)}`;
  elements["sample-image"].src = sample.image;
  elements["sample-image"].alt = `样本 ${formatIndex(sample.index)} 原图，${label}`;
  elements["sample-image"].classList.remove("uploaded");
  elements["sample-image"].hidden = false;
  elements["true-label"].textContent = label;
  for (const button of elements.samples.querySelectorAll("button")) {
    button.setAttribute("aria-pressed", String(Number(button.dataset.sample) === sample.index));
  }
  resetResults();
  if (connected) setStatus("待运行");
  updateControls();
}

function selectUpload() {
  const file = elements.upload.files[0];
  if (!file) return;
  if (uploadUrl) URL.revokeObjectURL(uploadUrl);
  uploadUrl = URL.createObjectURL(file);
  selected = {file};
  elements["sample-id"].textContent = "本地图片";
  elements["sample-image"].src = uploadUrl;
  elements["sample-image"].alt = file.name;
  elements["sample-image"].classList.add("uploaded");
  elements["sample-image"].hidden = false;
  elements["true-label"].textContent = "未标注";
  elements["compare-option"].hidden = false;
  for (const button of elements.samples.querySelectorAll("button")) button.setAttribute("aria-pressed", "false");
  resetResults();
  if (connected) setStatus("待运行");
  updateControls();
}

function showSamples() {
  for (const sample of samples) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "sample-choice";
    button.dataset.sample = sample.index;
    const image = document.createElement("img");
    image.src = sample.image;
    image.alt = "";
    image.width = image.height = 42;
    const caption = document.createElement("span");
    caption.textContent = `${formatIndex(sample.index)} · ${classes[sample.label]}`;
    button.append(image, caption);
    button.addEventListener("click", () => selectSample(sample));
    elements.samples.append(button);
  }
  elements["sample-count"].textContent = `${samples.length} 张 CIFAR-10 测试图片`;
  selectSample(samples[3]);
}

function setConnection(state, clockMhz) {
  connected = state === "connected";
  elements.connection.className = `connection ${state}`;
  elements["connection-text"].textContent = {
    connected: "实板已连接", connecting: "正在连接", disconnected: "板卡未连接",
  }[state];
  elements.clock.hidden = !connected;
  elements.clock.textContent = connected ? `${Number(clockMhz).toFixed(1)} MHz` : "";
  elements.reconnect.hidden = state !== "disconnected";
  updateControls();
}

async function post(path, form) {
  const options = form ? {method: "POST", body: form}
    : {method: "POST", headers: {"Content-Type": "application/json"}, body: "{}"};
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok) {
    const error = new Error(data.error);
    error.disconnected = Boolean(data.disconnected);
    error.liveImages = data.live_images;
    throw error;
  }
  return data;
}

async function connect() {
  setConnection("connecting");
  setStatus("正在连接 PYNQ-Z2…");
  try {
    const board = await post("/api/connect");
    elements["upload-controls"].hidden = !board.live_images;
    setConnection("connected", board.clock_mhz);
    setStatus("待运行");
  } catch (error) {
    if (error.liveImages !== undefined) elements["upload-controls"].hidden = !error.liveImages;
    setConnection("disconnected");
    setStatus(error.disconnected ? error.message : "连接失败，请重连。", true);
  }
}

function showResult(result) {
  elements.prediction.textContent = classes[result.prediction];
  const compared = Number.isFinite(result.scalar_cycles);
  const hasAutoTile = Number.isFinite(result.autotile_cycles);
  const displayedCycles = hasAutoTile ? result.autotile_cycles : result.epv_cycles;
  const max = compared ? Math.max(result.scalar_cycles, result.epv_cycles, displayedCycles) : displayedCycles;
  if (compared) {
    elements["scalar-cycles"].textContent = formatCount.format(result.scalar_cycles);
    elements["epv-cycles"].textContent = formatCount.format(result.epv_cycles);
    elements.speedup.textContent = `${(result.scalar_cycles / displayedCycles).toFixed(2)}×`;
    elements["speedup-label"].textContent = hasAutoTile ? "AutoTile 对标量 C" : "手写 EPV 对标量 C";
    elements["scalar-bar"].style.width = `${100 * result.scalar_cycles / max}%`;
    elements["epv-bar"].style.width = `${100 * result.epv_cycles / max}%`;
  }
  if (hasAutoTile) {
    elements["autotile-row"].hidden = false;
    elements["autotile-cycles"].textContent = formatCount.format(displayedCycles);
    elements["autotile-bar"].style.width = `${100 * displayedCycles / max}%`;
    const parts = result.autotile_layers?.map(value => formatCount.format(value));
    elements["autotile-layers"].textContent = parts
      ? `卷积一 ${parts[0]} · 卷积二 ${parts[1]} · 池化与分类 ${parts[2]} 周期` : "";
  }
  const boardMs = displayedCycles / (result.clock_mhz * 1000);
  const mode = hasAutoTile ? "AutoTile" : "手写 EPV";
  const stages = [`${mode} 板内推理 ${boardMs.toFixed(2)} ms`];
  if (Number.isInteger(result.image_id)) stages.push(`连续推理第 ${formatCount.format(result.image_id)} 张`);
  if (Number.isFinite(result.preprocess_ms)) stages.push(`图片预处理 ${result.preprocess_ms.toFixed(1)} ms`);
  if (Number.isFinite(result.board_request_ms)) stages.push(`板卡请求 ${result.board_request_ms.toFixed(1)} ms`);
  if (result.input_preview) {
    elements["input-pixels"].src = `data:image/png;base64,${result.input_preview}`;
    elements["input-size"].textContent = `板上输入 ${result.input_size} × ${result.input_size}`;
    elements["input-preview"].hidden = false;
  }
  if (result.label !== null) {
    const matches = result.label === result.prediction;
    elements["prediction-check"].textContent = matches ? "预测正确" : "预测与真实类别不同";
    elements["prediction-check"].className = matches ? "match" : "mismatch";
  }
  elements.agreement.textContent = compared
    ? hasAutoTile ? "四种实现的分类分数一致，AutoTile 与标量 C 的卷积及池化输出一致" : "三种实现的分类分数一致"
    : "AutoTile 快速分类";
  elements.agreement.className = compared ? "match" : "";
  if (Array.isArray(result.scores)) {
    const rows = result.scores.map((score, index) => {
      const item = document.createElement("li");
      item.textContent = `${classes[index]} ${score}`;
      return item;
    });
    elements.scores.replaceChildren(...rows);
    elements["class-scores"].hidden = false;
  }
  setStatus("实板推理完成");
  return stages;
}

async function run(event) {
  if (running || !connected || selected === null) return;
  const entered = performance.now();
  running = true;
  resetResults();
  setStatus(selected.file ? "正在运行本地图片…" : `正在运行样本 ${formatIndex(selected.index)}…`);
  updateControls();
  try {
    const started = performance.now();
    let result;
    if (selected.file) {
      const form = new FormData();
      form.append("image", selected.file);
      form.append("compare", String(elements.compare.checked));
      result = await post("/api/infer/image", form);
    } else {
      result = await post(`/api/infer/${selected.index}`);
    }
    const responseReceived = performance.now();
    setConnection("connected", result.clock_mhz);
    const stages = showResult(result);
    const resultUpdated = performance.now();
    await new Promise(resolve => requestAnimationFrame(resolve));
    const shown = performance.now();
    const totalMs = shown - started;
    elements.elapsed.textContent = [...stages, `网页总用时 ${totalMs.toFixed(0)} ms`].join(" · ");
    if (selected.file) {
      elements.elapsed.dispatchEvent(new CustomEvent("epv32-image-result", {
        bubbles: true,
        detail: {
          total_ms: totalMs,
          click_to_frame_ms: shown - event.timeStamp,
          click_delay_ms: entered - event.timeStamp,
          request_setup_ms: started - entered,
          browser_request_ms: responseReceived - started,
          display_ms: shown - responseReceived,
          result_update_ms: resultUpdated - responseReceived,
          frame_wait_ms: shown - resultUpdated,
          service_ms: result.service_ms,
          preprocess_ms: result.preprocess_ms,
          board_request_ms: result.board_request_ms,
          arm_wait_ms: result.arm_wait_ms,
          axi_upload_ms: result.axi_upload_ms,
          axi_read_ms: result.axi_read_ms,
          cycles: result.autotile_cycles,
          clock_mhz: result.clock_mhz,
          prediction: result.prediction,
          scores: result.scores,
        },
      }));
    }
  } catch (error) {
    if (error.disconnected) setConnection("disconnected");
    setStatus(error.message || "实板推理失败，请重试。", true);
  } finally {
    running = false;
    updateControls();
  }
}

elements.run.addEventListener("click", run);
elements.reconnect.addEventListener("click", connect);
elements.upload.addEventListener("change", selectUpload);
elements.compare.addEventListener("change", () => {
  resetResults();
  if (connected) setStatus("待运行");
});

async function start() {
  try {
    const response = await fetch("/static/samples/index.json");
    const data = await response.json();
    samples = data.samples;
    classes = data.classes;
    showSamples();
  } catch {
    setStatus("样本文件未加载，请刷新页面。", true);
    return;
  }
  await connect();
}

start();
