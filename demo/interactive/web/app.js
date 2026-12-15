"use strict";

const el = (id) => document.getElementById(id);
const views = [...document.querySelectorAll("[data-view]")];
const operations = {
  grasp: { route: "run", button: "Run grasp", capability: "scheduler" },
  motion: { route: "motion/whole-body", button: "Plan motion", capability: "planner" },
  ik: { route: "ik", button: "Solve IK", capability: "ik" },
};
const busyPhases = new Set(["loading", "planning", "running"]);
const statusNames = {idle: "Idle", loading: "Loading", planning: "Planning", running: "Running", ready: "Ready", complete: "Complete", error: "Error"};

let catalog, state, health;
let selectedView = "overview";
let displayedFrame = null;
let pendingFrame = null;
let contextKey = null;
let lastPlan = null;
let lastReplay = null;
let requestInFlight = false;
let stateConnected = false;
let stateRequest = 0;

async function api(path, data) {
  const options = data === undefined ? {cache: "no-store"} : {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(data),
  };
  const response = await fetch("/api/" + path, options);
  const body = await response.json();
  if (!response.ok) throw new Error(body.error || body.reason || ("HTTP " + response.status));
  return body;
}

function setError(message = "") {
  el("error").textContent = message;
  el("error").hidden = !message;
}

function options(select, rows, value, describe) {
  select.replaceChildren(...rows.map((item) => new Option(describe(item), value(item))));
}

function populateTargets() {
  const scene = catalog.scenes.find((entry) => entry.id === el("scene").value);
  options(el("target"), scene.targets, (item) => item.id, (item) => item.id + " · " + item.model.replaceAll("_", " "));
}

function format(vector, places = 4) {
  return vector ? vector.map((value) => Number(value.toFixed(places))).join(", ") : "—";
}

function vector(name, count) {
  const values = el(name).value.trim().split(/(?:,\s*|\s+)/).filter(Boolean).map(Number);
  if (values.length !== count || !values.every(Number.isFinite)) {
    throw new Error(el(name).labels[0].textContent + " requires " + count + " numbers.");
  }
  return values;
}

function fillMotion(context) {
  el("goal-base").value = format(context.base_config, 6);
  el("goal-arm").value = format(context.arm_joints, 6);
}

function fillIK(context) {
  el("goal-xyz").value = format(context.goal_xyz, 6);
  el("goal-xyzw").value = format(context.goal_xyzw, 6);
}

function busy() {
  return requestInFlight || busyPhases.has(state?.phase);
}

function sceneMatches() {
  return Boolean(state?.scene === el("scene").value && state?.task === Number(el("target").value));
}

function capability(mode) {
  if (!health?.capabilities) return {ready: false, reason: health?.reason || "Checking remote prerequisites…"};
  const capabilities = health.capabilities;
  if (mode === "ik" && !capabilities.planner.ready) return capabilities.planner;
  if (mode === "grasp" && capabilities.scheduler.ready) {
    const detector = capabilities.detector.backends?.[el("detector").value] || capabilities.detector;
    if (!detector.ready) return detector;
  }
  return capabilities[operations[mode].capability];
}

function refresh() {
  const mode = el("mode").value;
  const supported = capability(mode);
  const blocked = busy() || !catalog;
  const hasFrame = Boolean(stateConnected && state?.frame_id && displayedFrame === state.frame_id && sceneMatches());
  const canPlace = hasFrame && state?.can_place && !blocked;
  el("scene").disabled = blocked;
  el("target").disabled = blocked;
  el("load").disabled = blocked;
  el("reset").disabled = !canPlace;
  el("surface").classList.toggle("can-place", canPlace);
  el("placement-help").textContent = canPlace ? "Click a surface to position the target." :
    (hasFrame ? "Load the scene to reposition the target." : "Load the selected scene and target.");
  for (const button of views) {
    button.disabled = blocked;
    button.setAttribute("aria-pressed", String(button.dataset.view === selectedView));
  }
  for (const kind of Object.keys(operations)) el(kind + "-fields").hidden = kind !== mode;
  el("attempts-field").hidden = !catalog?.methods.find((item) => item.id === el("method").value)?.has_attempts;
  el("attempts").disabled = el("attempts-field").hidden || mode !== "grasp";
  el("prerequisite").hidden = supported.ready;
  el("prerequisite").textContent = supported.reason || "Remote capability unavailable.";
  el("submit").textContent = operations[mode].button;
  el("submit").disabled = blocked || !hasFrame || !supported.ready;
  el("cancel").hidden = state?.phase !== "running";
  el("cancel").disabled = requestInFlight;
  el("execute").disabled = blocked || !hasFrame || !state?.plan?.id;
  el("current-motion").disabled = !hasFrame || !state?.context;
  el("current-ik").disabled = !hasFrame || !state?.context;
  el("position").textContent = hasFrame ? format(state.position, 3) : "—";
}

function showFrame(id) {
  if (!id) {
    displayedFrame = null;
    pendingFrame = null;
    el("frame").hidden = true;
    el("placeholder").hidden = false;
    el("placeholder").textContent = state?.message || "Load a scene preview.";
    return;
  }
  if (id === displayedFrame || id === pendingFrame) return;
  pendingFrame = id;
  const image = new Image();
  image.onload = () => {
    if (pendingFrame !== id) return;
    displayedFrame = id;
    pendingFrame = null;
    el("frame").src = image.src;
    el("frame").hidden = false;
    el("placeholder").hidden = true;
    refresh();
  };
  image.onerror = () => {
    if (pendingFrame !== id) return;
    pendingFrame = null;
    displayedFrame = null;
    el("frame").hidden = true;
    el("placeholder").hidden = false;
    el("placeholder").textContent = "Preview unavailable. Retrying…";
    refresh();
  };
  image.src = "/api/frame/" + id + ".jpg";
}

function showPath(points) {
  const canvas = el("path-preview");
  const ctx = canvas.getContext("2d");
  const width = canvas.width, height = canvas.height;
  const xs = points.map((point) => point[0]);
  const ys = points.map((point) => point[1]);
  const xMid = (Math.min(...xs) + Math.max(...xs)) / 2;
  const yMid = (Math.min(...ys) + Math.max(...ys)) / 2;
  const margin = 28;
  const zoom = Math.min((width - 2 * margin) / Math.max(Math.max(...xs) - Math.min(...xs), 0.2),
    (height - 2 * margin) / Math.max(Math.max(...ys) - Math.min(...ys), 0.2));
  const position = (point) => [width / 2 + (point[0] - xMid) * zoom, height / 2 - (point[1] - yMid) * zoom];

  ctx.fillStyle = "#f4f6f0";
  ctx.fillRect(0, 0, width, height);
  ctx.strokeStyle = "#cbd5cb";
  ctx.beginPath();
  ctx.moveTo(0, height / 2);
  ctx.lineTo(width, height / 2);
  ctx.moveTo(width / 2, 0);
  ctx.lineTo(width / 2, height);
  ctx.stroke();
  ctx.fillStyle = "#495950";
  ctx.font = "15px system-ui";
  ctx.fillText("world X", width - 66, height / 2 + 21);
  ctx.fillText("world Y", width / 2 + 9, 21);
  ctx.beginPath();
  ctx.strokeStyle = "#265b4a";
  ctx.lineWidth = 4;
  points.forEach((point, index) => {
    if (index === 0) ctx.moveTo(...position(point));
    else ctx.lineTo(...position(point));
  });
  ctx.stroke();
  const start = position(points[0]), end = position(points.at(-1));
  [[start, "#c78349"], [end, "#265b4a"]].forEach(([point, color]) => {
    ctx.beginPath();
    ctx.fillStyle = color;
    ctx.arc(...point, 6, 0, 2 * Math.PI);
    ctx.fill();
  });
}

function showPlan(plan) {
  const key = JSON.stringify(plan);
  if (key === lastPlan) return;
  lastPlan = key;
  el("plan-panel").hidden = !plan;
  if (!plan) return;
  el("execute").hidden = !plan.id;
  el("waypoints").textContent = plan.waypoints ? plan.waypoints + " aligned waypoints" : "IK joint solution";
  el("arm-preview").textContent = format(plan.arm_goal);
  el("path-preview").hidden = !plan.base_path?.length;
  if (plan.base_path?.length) showPath(plan.base_path);
}

function showResult(result, replay) {
  el("result-panel").hidden = !result;
  if (!result) return;
  el("result-status").textContent = result.success === true ? "Succeeded" :
    (result.success === false ? "Unsuccessful" : "Unverified");
  const lift = Number.isFinite(result.lift_height_m) ? (result.lift_height_m * 100).toFixed(1) + " cm" : null;
  const values = [["Run", state.run_id], ["Planner", result.planner_success], ["Object hold", result.object_hold_success ?? result.hold_success ?? result.grasp_hold],
    ["Lift", lift], ["Collision", result.collision_detected], ["Map", result.map_source], ["Waypoints", result.waypoints]];
  const metrics = el("result-details");
  if (metrics.dataset.key !== JSON.stringify(values)) {
    metrics.dataset.key = JSON.stringify(values);
    metrics.replaceChildren(...values.filter((row) => row[1] != null).map(([label, value]) => {
      const item = document.createElement("div"), name = document.createElement("dt"), display = document.createElement("dd");
      name.textContent = label;
      display.textContent = typeof value === "boolean" ? (value ? "Yes" : "No") : value;
      item.append(name, display);
      return item;
    }));
  }
  const details = result.error || result.failure_reason?.replaceAll("_", " ") || result.replay_error;
  el("result-error").hidden = !details;
  el("result-error").textContent = details || "";
  el("replay").hidden = !replay;
  if (lastReplay !== replay) {
    lastReplay = replay;
    if (replay) {
      el("video").src = replay;
      el("download").href = replay;
    } else {
      el("video").removeAttribute("src");
    }
  }
}

function applyState(update) {
  if (!stateConnected) setError();
  stateConnected = true;
  state = update;
  el("phase").dataset.phase = update.phase;
  el("phase").textContent = statusNames[update.phase] || update.phase;
  el("activity").textContent = update.message;
  const key = [update.scene, update.task, update.context?.base_config, update.context?.arm_joints].join("|");
  if (update.context && contextKey !== key) {
    contextKey = key;
    fillMotion(update.context);
    fillIK(update.context);
  }
  showFrame(update.frame_id);
  showPlan(update.plan);
  showResult(update.result, update.replay_url);
  refresh();
}

async function action(route, payload) {
  if (requestInFlight) return;
  if ("frame_id" in payload && (!stateConnected || !sceneMatches() ||
      !displayedFrame || displayedFrame !== state?.frame_id || payload.frame_id !== displayedFrame)) return;
  stateRequest++;
  requestInFlight = true;
  setError();
  refresh();
  try {
    await api(route, payload);
    applyState(await api("state"));
  } catch (error) {
    stateConnected = false;
    setError(error.message);
  } finally {
    requestInFlight = false;
    refresh();
  }
}

function load() {
  return action("preview", {scene: el("scene").value, task: Number(el("target").value), view: selectedView});
}

async function pollState() {
  try {
    if (requestInFlight) return;
    const revision = ++stateRequest;
    const update = await api("state");
    if (revision === stateRequest) applyState(update);
  } catch (error) {
    stateConnected = false;
    setError(error.message);
    refresh();
  } finally {
    window.setTimeout(pollState, busy() ? 150 : 450);
  }
}

async function pollHealth() {
  try {
    health = await api("remote-health");
    el("connection").textContent = "SSH planner connected";
  } catch (error) {
    health = {reason: error.message};
    el("connection").textContent = "SSH planner offline";
  } finally {
    refresh();
    window.setTimeout(pollHealth, 5000);
  }
}

el("scene").addEventListener("change", () => { populateTargets(); load(); });
el("target").addEventListener("change", load);
el("load").addEventListener("click", load);
el("reset").addEventListener("click", () => action("reset", {frame_id: displayedFrame}));
el("cancel").addEventListener("click", () => action("cancel", {}));
el("current-motion").addEventListener("click", () => fillMotion(state.context));
el("current-ik").addEventListener("click", () => fillIK(state.context));
el("execute").addEventListener("click", () => action("execute", {frame_id: state.frame_id, plan_id: state.plan.id}));
el("frame").addEventListener("click", (event) => {
  if (!el("surface").classList.contains("can-place")) return;
  const box = el("frame").getBoundingClientRect();
  action("place", {frame_id: displayedFrame, u: (event.clientX - box.left) / box.width, v: (event.clientY - box.top) / box.height});
});
for (const button of views) button.addEventListener("click", () => { selectedView = button.dataset.view; load(); });
for (const id of ["mode", "method", "detector"]) el(id).addEventListener("change", refresh);

el("controls").addEventListener("submit", (event) => {
  event.preventDefault();
  const mode = el("mode").value;
  if (el("submit").disabled) return;
  const payload = {frame_id: displayedFrame};
  try {
    if (mode === "grasp") Object.assign(payload, {
      method: el("method").value, detector: el("detector").value, replanning: el("replanning").checked,
      dynamic_obstacles: el("dynamic").checked, max_attempts: Number(el("attempts").value), map_source: el("map-source").value,
    });
    if (mode === "motion") Object.assign(payload, {goal_base: vector("goal-base", 3), goal_arm: vector("goal-arm", 8)});
    if (mode === "ik") Object.assign(payload, {goal_xyz: vector("goal-xyz", 3), goal_xyzw: vector("goal-xyzw", 4)});
    action(operations[mode].route, payload);
  } catch (error) {
    setError(error.message);
  }
});

async function start() {
  try {
    [catalog, state] = await Promise.all([api("catalog"), api("state")]);
    options(el("scene"), catalog.scenes, (item) => item.id, (item) => item.id);
    options(el("method"), catalog.methods, (item) => item.id, (item) => item.label);
    options(el("detector"), catalog.detectors, (item) => item.id, (item) => item.label);
    el("method").value = catalog.defaults.method;
    el("detector").value = catalog.defaults.detector;
    el("scene").value = state.scene || catalog.defaults.scene;
    populateTargets();
    el("target").value = state.task ?? catalog.defaults.task;
    selectedView = state.view || selectedView;
    applyState(state);
    pollState();
    pollHealth();
    if (!state.scene) load();
  } catch (error) {
    setError(error.message);
  }
}

start();
