"use strict";

const element = (id) => document.getElementById(id);
const ui = {
  scene: element("scene"),
  task: element("task"),
  method: element("method"),
  detector: element("detector"),
  mapSource: element("map-source"),
  replanning: element("replanning"),
  dynamicObstacles: element("dynamic-obstacles"),
  attempts: element("max-attempts"),
  attemptsField: element("attempts-field"),
  views: Array.from(document.querySelectorAll("[data-view]")),
  form: element("setup-form"),
  run: element("run-grasp"),
  reset: element("reset-target"),
  preview: element("load-preview"),
  image: element("preview-image"),
  surface: element("preview-surface"),
  marker: element("click-marker"),
  placeholder: element("preview-placeholder"),
  instructions: element("viewer-instructions"),
  position: element("target-position"),
  phase: element("phase"),
  message: element("activity-message"),
  error: element("activity-error"),
  reconnect: element("reconnect"),
  result: element("result-panel"),
  resultStatus: element("result-status"),
  resultMetrics: element("result-metrics"),
  resultPlanner: element("result-planner"),
  resultHold: element("result-hold"),
  resultCollision: element("result-collision"),
  resultMap: element("result-map"),
  resultMessage: element("result-message"),
  replayError: element("replay-error"),
  replay: element("replay-panel"),
  video: element("replay-video"),
  download: element("replay-download"),
};

const app = {
  catalog: null,
  state: null,
  view: "overview",
  pending: false,
  connected: false,
  connectionError: "",
  actionError: "",
  pollTimer: null,
  requestVersion: 0,
  loadingFrame: false,
  frameId: null,
  imageUrl: null,
  replayUrl: null,
  aim: { u: 0.5, v: 0.5 },
};

const phaseLabels = {
  idle: "Idle",
  loading: "Loading preview",
  ready: "Ready",
  placing: "Placing target",
  running: "Grasp in progress",
  complete: "Complete",
  error: "Error",
};

const busyPhases = new Set(["loading", "placing", "running"]);
const mapLabels = { auto: "Automatic", canonical: "Canonical map", live_depth: "Live depth" };

function setText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function selectedScene() {
  return app.catalog?.scenes.find((scene) => String(scene.id) === ui.scene.value);
}

function selectedTarget() {
  return selectedScene()?.targets.find((target) => String(target.id) === ui.task.value);
}

function selectedMethod() {
  return app.catalog?.methods.find((method) => String(method.id) === ui.method.value);
}

function setOptions(select, values, currentValue, label) {
  select.replaceChildren(...values.map((item) => new Option(label(item), item.id)));
  if (values.some((item) => String(item.id) === String(currentValue))) {
    select.value = currentValue;
  }
}

function setTargets(taskId) {
  setOptions(ui.task, selectedScene()?.targets ?? [], taskId, (target) => {
    const name = target.model.replace(/^\d+[_-]/, "").replaceAll(/[_-]+/g, " ");
    return `${name} · Task ${target.id}`;
  });
}

function setCatalog(catalog) {
  app.catalog = catalog;
  const defaults = catalog.defaults;
  setOptions(ui.scene, catalog.scenes, defaults.scene, (scene) => scene.id.replace(/^scene_/, "Scene "));
  setTargets(defaults.task);
  setOptions(ui.method, catalog.methods, defaults.method, (method) => method.label);
  setOptions(ui.detector, catalog.detectors, defaults.detector, (detector) => detector.label);
  ui.mapSource.value = defaults.map_source;
  ui.replanning.checked = defaults.replanning;
  ui.dynamicObstacles.checked = defaults.dynamic_obstacles;
  ui.attempts.value = defaults.max_attempts;
  app.view = defaults.view;
}

async function requestJson(path, data) {
  const options = { cache: "no-store" };
  if (data !== undefined) {
    options.method = "POST";
    options.headers = { "Content-Type": "application/json" };
    options.body = JSON.stringify(data);
  }
  const response = await fetch(path, options);
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new Error(body?.error || `Request failed (HTTP ${response.status}).`);
  if (body === null) throw new Error("The simulator returned an invalid response.");
  return body;
}

function syncPreviewControls(state) {
  if (state.scene != null && app.catalog.scenes.some((scene) => String(scene.id) === String(state.scene))) {
    if (ui.scene.value !== String(state.scene)) {
      ui.scene.value = state.scene;
      setTargets(state.task);
    } else if (state.task != null && ui.task.value !== String(state.task)) {
      ui.task.value = state.task;
    }
  }
  if (ui.views.some((button) => button.dataset.view === state.view)) app.view = state.view;
}

function applyState(state) {
  if (app.state?.phase === "placing" && state.phase !== "placing") ui.marker.hidden = true;
  app.state = state;
  app.connected = true;
  app.connectionError = "";
  syncPreviewControls(state);
  render();
  void loadFrame(state.frame_id);
}

function isBusy() {
  return app.pending || busyPhases.has(app.state?.phase);
}

function hasCurrentFrame() {
  return app.frameId != null && app.frameId === String(app.state?.frame_id);
}

function canPlace() {
  return app.connected && !isBusy() && app.state?.phase === "ready" && hasCurrentFrame();
}

function render() {
  const phase = app.state?.phase ?? "idle";
  const locked = !app.connected || !app.catalog || isBusy();
  const hasAttempts = Boolean(selectedMethod()?.has_attempts);
  for (const input of [ui.scene, ui.task, ui.method, ui.detector, ui.mapSource, ui.replanning, ui.dynamicObstacles]) {
    input.disabled = locked;
  }
  ui.task.disabled = locked || !selectedScene()?.targets.length;
  ui.attemptsField.hidden = !hasAttempts;
  ui.attempts.disabled = locked || !hasAttempts;
  ui.run.disabled = locked || !hasCurrentFrame() || !["ready", "complete"].includes(phase)
    || !selectedMethod() || !ui.detector.value;
  setText(ui.run, phase === "complete" ? "Run again" : "Run grasp");
  ui.reset.disabled = !canPlace();
  ui.preview.hidden = locked || !["idle", "complete", "error"].includes(phase);
  setText(ui.preview, phase === "complete" ? "Edit target position" : "Load preview");
  ui.reconnect.hidden = !app.connectionError;

  for (const button of ui.views) {
    button.disabled = locked || !selectedTarget();
    button.setAttribute("aria-pressed", String(button.dataset.view === app.view));
  }

  ui.phase.dataset.phase = app.connectionError ? "error" : phase;
  setText(ui.phase, app.connectionError ? "Disconnected" : app.state ? phaseLabels[phase] : "Connecting");
  setText(ui.message, app.state?.message || "Choose a scene and target to begin.");
  const error = app.connectionError || app.actionError;
  ui.error.hidden = !error;
  setText(ui.error, error);

  const position = app.state?.position;
  const axes = ["X", "Y", "Z"];
  setText(ui.position, Array.isArray(position) && position.length === 3 && position.every(Number.isFinite)
    ? position.map((coordinate, i) => `${axes[i]} ${(Math.abs(coordinate) < 0.0005 ? 0 : coordinate).toFixed(3)}`).join(" · ") + " m"
    : "—");

  ui.surface.classList.toggle("can-place", canPlace());
  ui.image.tabIndex = canPlace() ? 0 : -1;
  if (canPlace()) ui.image.setAttribute("aria-describedby", "placement-keys");
  else ui.image.removeAttribute("aria-describedby");
  ui.placeholder.hidden = app.frameId !== null;
  ui.image.hidden = app.frameId === null;
  ui.image.alt = phase === "running" || phase === "complete"
    ? "Simulation scene and robot head camera during the grasp"
    : "Preview of the selected scene and target";
  setText(ui.placeholder, phase === "loading" ? "Loading scene preview…" : "Waiting for a scene preview");
  setText(ui.instructions, canPlace() ? "Click the scene to move the selected target."
    : phase === "placing" ? "Checking the selected position…"
      : phase === "running" || phase === "complete" ? "Scene and robot head camera"
        : "Select a scene and target to load the preview.");

  renderResult(app.state?.result, app.state?.replay_url);
}

function outcome(value, passed, failed) {
  if (value === true) return passed;
  if (value === false) return failed;
  return "—";
}

function renderResult(result, replayUrl) {
  ui.result.hidden = !result && !replayUrl;
  ui.resultMetrics.hidden = !result;
  if (result) {
    ui.resultStatus.dataset.success = String(result.success);
    setText(ui.resultStatus, outcome(result.success, "Succeeded", "Failed"));
    setText(ui.resultPlanner, outcome(result.planner_success, "Succeeded", "Failed"));
    setText(ui.resultHold, outcome(result.hold_success, "Held", "Not held"));
    setText(ui.resultCollision, outcome(result.collision_detected, "Detected", "None detected"));
    setText(ui.resultMap, mapLabels[result.map_source] ?? result.map_source ?? "—");
  }
  const detail = result?.failure_reason || result?.planner_message || "";
  ui.resultMessage.hidden = !detail;
  setText(ui.resultMessage, detail);
  ui.replayError.hidden = !result?.replay_error;
  setText(ui.replayError, result?.replay_error ?? "");
  ui.replay.hidden = !replayUrl;
  if (app.replayUrl !== (replayUrl || null)) {
    app.replayUrl = replayUrl || null;
    if (replayUrl) {
      ui.video.src = replayUrl;
      ui.download.href = replayUrl;
    } else {
      ui.download.removeAttribute("href");
      ui.video.removeAttribute("src");
      ui.video.load();
    }
  }
}

async function loadFrame(frameId) {
  if (frameId == null || String(frameId) === app.frameId || app.loadingFrame) return;
  app.loadingFrame = true;
  let objectUrl;
  try {
    const response = await fetch(`/api/frame/${encodeURIComponent(frameId)}.jpg`, { cache: "no-store" });
    if (!response.ok) return;
    objectUrl = URL.createObjectURL(await response.blob());
    const image = new Image();
    image.src = objectUrl;
    await image.decode();
    if (String(app.state?.frame_id) !== String(frameId)) return;
    ui.image.src = objectUrl;
    if (app.imageUrl) URL.revokeObjectURL(app.imageUrl);
    app.imageUrl = objectUrl;
    app.frameId = String(frameId);
    app.aim = { u: 0.5, v: 0.5 };
    objectUrl = null;
    ui.marker.hidden = true;
    render();
  } catch {
    // A newer frame can replace this one while a request is pending. Polling gets the latest.
  } finally {
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    app.loadingFrame = false;
  }
}

function showConnectionError(error) {
  app.connected = false;
  app.connectionError = `Could not reach the simulator. ${error.message}`;
  render();
}

function schedulePoll() {
  clearTimeout(app.pollTimer);
  if (!app.pending && app.catalog) {
    let delay = 850;
    if (app.connectionError) delay = 1600;
    else if (app.state?.phase === "running") delay = 130;
    else if (isBusy()) delay = 350;
    app.pollTimer = setTimeout(pollState, delay);
  }
}

async function pollState() {
  if (app.pending) return;
  const version = app.requestVersion;
  try {
    const state = await requestJson("/api/state");
    if (!app.pending && version === app.requestVersion) applyState(state);
  } catch (error) {
    if (!app.pending && version === app.requestVersion) showConnectionError(error);
  } finally {
    if (version === app.requestVersion) schedulePoll();
  }
}

async function postAction(path, payload) {
  if (app.pending) return;
  clearTimeout(app.pollTimer);
  app.requestVersion += 1;
  app.pending = true;
  app.actionError = "";
  render();
  try {
    await requestJson(path, payload);
  } catch (error) {
    app.actionError = error.message;
    ui.marker.hidden = true;
  }
  try {
    applyState(await requestJson("/api/state"));
  } catch (error) {
    showConnectionError(error);
  } finally {
    app.pending = false;
    if (path === "/api/place" && app.state?.phase !== "placing") ui.marker.hidden = true;
    render();
    schedulePoll();
  }
}

function loadPreview() {
  const scene = selectedScene();
  const target = selectedTarget();
  if (scene && target) {
    ui.marker.hidden = true;
    return postAction("/api/preview", { scene: scene.id, task: target.id, view: app.view });
  }
  return Promise.resolve();
}

async function initialize() {
  if (app.pending) return;
  clearTimeout(app.pollTimer);
  app.requestVersion += 1;
  app.pending = true;
  try {
    const [catalog, state] = await Promise.all([requestJson("/api/catalog"), requestJson("/api/state")]);
    if (!app.catalog) setCatalog(catalog);
    applyState(state);
  } catch (error) {
    showConnectionError(error);
  } finally {
    app.pending = false;
    render();
  }
  if (app.connected && app.state?.phase === "idle") await loadPreview();
  schedulePoll();
}

ui.scene.addEventListener("change", () => { setTargets(); void loadPreview(); });
ui.task.addEventListener("change", () => { void loadPreview(); });
ui.method.addEventListener("change", render);
ui.detector.addEventListener("change", render);
ui.preview.addEventListener("click", () => { void loadPreview(); });
ui.reconnect.addEventListener("click", () => { void initialize(); });
for (const button of ui.views) {
  button.addEventListener("click", () => {
    if (app.view !== button.dataset.view || app.state?.phase === "error") {
      app.view = button.dataset.view;
      void loadPreview();
    }
  });
}

function aimAt(u, v) {
  app.aim = { u: Math.max(0, Math.min(1, u)), v: Math.max(0, Math.min(1, v)) };
  ui.marker.style.left = `${app.aim.u * 100}%`;
  ui.marker.style.top = `${app.aim.v * 100}%`;
  ui.marker.hidden = false;
}

function placeTarget() {
  return postAction("/api/place", { frame_id: app.state.frame_id, ...app.aim });
}

ui.image.addEventListener("click", (event) => {
  if (!canPlace()) return;
  const bounds = ui.image.getBoundingClientRect();
  aimAt((event.clientX - bounds.left) / bounds.width, (event.clientY - bounds.top) / bounds.height);
  void placeTarget();
});

ui.image.addEventListener("keydown", (event) => {
  if (!canPlace()) return;
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    aimAt(app.aim.u, app.aim.v);
    void placeTarget();
    return;
  }
  const vectors = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] };
  if (Object.hasOwn(vectors, event.key)) {
    event.preventDefault();
    const [du, dv] = vectors[event.key];
    const step = event.shiftKey ? 0.1 : 0.02;
    aimAt(app.aim.u + du * step, app.aim.v + dv * step);
  }
});

ui.reset.addEventListener("click", () => {
  ui.marker.hidden = true;
  void postAction("/api/reset", { frame_id: app.state.frame_id });
});

ui.form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (ui.run.disabled) return;
  const payload = {
    frame_id: app.state.frame_id,
    method: ui.method.value,
    detector: ui.detector.value,
    map_source: ui.mapSource.value,
    replanning: ui.replanning.checked,
    dynamic_obstacles: ui.dynamicObstacles.checked,
  };
  if (selectedMethod().has_attempts) payload.max_attempts = ui.attempts.valueAsNumber;
  void postAction("/api/run", payload);
});

void initialize();
