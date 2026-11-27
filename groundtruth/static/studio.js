const byId = (id) => document.getElementById(id);
const form = byId("move");
const commands = byId("commands");
const notice = byId("notice");
const image = byId("video");
const predictionForm = byId("predict");
const predictionControls = byId("prediction-controls");
const predictionSummary = byId("prediction-summary");
const candidateList = byId("candidates");
const executeButton = byId("execute-plan");
const missionForm = byId("mission-form");
const missionInput = byId("mission-instruction");
const missionControls = byId("mission-controls");
const interpretButton = byId("interpret-button");
const predictMissionButton = byId("predict-mission");
const interpretationStatus = byId("interpretation-status");
const wallForm = byId("wall-form");
const redForm = byId("red-form");
const emergencyStop = byId("emergency-stop");
let environmentKey = "";
let environmentPending = false;
let scenePaused = false;
let priorSimTime = null;
let timelineKey = "";
let mission = null;
let modelAvailable = false;
let interpreting = false;
let currentPlan = null;
let predictionPending = false;
let executionPending = false;
let workspaceRunning = false;
let executionRunning = false;
const position = (values) => values.map((value) => value.toFixed(3)).join(", ");

function updatePredictionControls() {
  const busy = !workspaceRunning || interpreting || predictionPending || executionPending || executionRunning;
  predictionControls.disabled = busy;
  executeButton.disabled = busy || currentPlan?.selected_index == null;
  missionControls.disabled = busy;
  interpretButton.disabled = !modelAvailable;
  predictMissionButton.disabled = busy || mission === null;
}

function updateEnvironmentControls() {
  for (const id of ["wall-controls", "red-controls"]) {
    byId(id).disabled = !workspaceRunning || environmentPending || scenePaused;
  }
  emergencyStop.disabled = !workspaceRunning;
}

function showExecution(execution, planning) {
  const state = execution?.state;
  const active = state === "running" || state === "paused" || state === "replanning";
  executionRunning = active;
  scenePaused = state === "paused" || state === "replanning";
  byId("mission-state").textContent = planning || predictionPending
    ? "Planning"
    : state === "running" ? "Executing" : state ? state[0].toUpperCase() + state.slice(1) : "Idle";
  byId("execution-status").textContent = execution
    ? `${execution.strategy} — ${execution.outcome?.reason ?? (
        active ? execution.phase : "Delivery completed."
      )}`
    : "";
  const key = JSON.stringify([execution?.timeline, execution?.replan_ms, planning]);
  if (key === timelineKey) return;
  timelineKey = key;
  const events = (execution?.timeline ?? []).map((event) => {
    const row = document.createElement("li");
    row.textContent = `${event.time_s.toFixed(2)} s · ${event.message}`;
    return row;
  });
  const rejected = execution?.rejected_futures ?? [];
  const pieces = [];
  if (planning) pieces.push("Evaluating initial candidate routes.");
  if (execution?.replan_ms != null) {
    pieces.push(`Replan ${execution.replan_attempts} · ${execution.replan_ms.toFixed(0)} ms · ${rejected.length} rejected futures`);
  }
  if (execution?.outcome) {
    pieces.push(`${execution.outcome.unintended_contacts.length} unintended contact pairs in live execution`);
  }
  byId("replan-summary").textContent = pieces.join(" · ");
  const rejections = rejected.map((failure) => {
    const row = document.createElement("li");
    row.textContent = `Prediction rejected ${failure.strategy} — ${failure.reason ?? failure.reason_code}`;
    return row;
  });
  byId("decisions").replaceChildren(...events, ...rejections);
}

function showEnvironment(environment, world) {
  const key = JSON.stringify(environment);
  if (key !== environmentKey) {
    const fields = wallForm.elements;
    fields.namedItem("enabled").checked = environment.wall_enabled;
    const [x, y] = environment.wall_center_xy;
    const [length, width, height] = environment.wall_dimensions;
    for (const [name, value] of Object.entries({ x, y, length, width, height })) {
      fields.namedItem(name).value = value;
    }
    environmentKey = key;
  }
  if (priorSimTime === null || world.time < priorSimTime) {
    const [x, y] = world.objects[1].position;
    redForm.elements.namedItem("x").value = x.toFixed(3);
    redForm.elements.namedItem("y").value = y.toFixed(3);
  }
  priorSimTime = world.time;
}

function showState({ simulation, video, world, execution, environment, planning }) {
  byId("physics").textContent = simulation;
  byId("time").textContent = `${world.time.toFixed(2)} s`;
  byId("video-status").textContent = video;
  workspaceRunning = simulation === "running";
  commands.disabled = !workspaceRunning;
  showExecution(execution, planning);
  showEnvironment(environment, world);
  updateEnvironmentControls();
  updatePredictionControls();
  const rows = [
    ["Tool XYZ", position(world.robot.position)],
    ["Target XYZ", position(world.robot.target)],
    ["Jaw opening", `${(1000 * world.robot.jaw_opening).toFixed(1)} mm`],
    ["Grip contact", world.robot.gripping ?? "—"],
    ["Blue box XYZ", position(world.objects[0].position)],
    ["Fragile XYZ", position(world.objects[1].position)],
    ["Destination XYZ", position(world.destination.position)],
    ["Contacts", world.contacts.length],
  ];
  byId("state").replaceChildren(...rows.flatMap(([label, value]) => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    return [term, detail];
  }));
}

function connect() {
  const scheme = location.protocol === "https:" ? "wss:" : "ws:";
  const socket = new WebSocket(`${scheme}//${location.host}/ws/state`);
  socket.onopen = () => { byId("connection").textContent = "Connected"; };
  socket.onmessage = (event) => showState(JSON.parse(event.data));
  socket.onclose = () => {
    byId("connection").textContent = "Reconnecting";
    byId("physics").textContent = "Unknown";
    byId("video-status").textContent = "Unknown";
    commands.disabled = true;
    workspaceRunning = false;
    updateEnvironmentControls();
    updatePredictionControls();
    setTimeout(connect, 1000);
  };
}

async function applyEnvironment(edit) {
  const status = byId("environment-status");
  environmentPending = true;
  updateEnvironmentControls();
  try {
    const response = await fetch("/api/environment", {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(edit),
    });
    if (!response.ok) {
      const { detail } = await response.json();
      throw new Error(typeof detail === "string" ? detail : "Check the placement values.");
    }
    if (currentPlan) {
      clearPrediction();
      updatePredictionControls();
    }
    status.textContent = "Environment updated.";
  } catch (error) {
    status.textContent = error.message;
  } finally {
    environmentPending = false;
    updateEnvironmentControls();
  }
}

wallForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const values = new FormData(wallForm);
  applyEnvironment({ wall: {
    enabled: values.has("enabled"),
    center_xy: ["x", "y"].map((key) => Number(values.get(key))),
    dimensions: ["length", "width", "height"].map((key) => Number(values.get(key))),
  } });
});
redForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const values = new FormData(redForm);
  applyEnvironment({ red_center_xy: ["x", "y"].map((key) => Number(values.get(key))) });
});
emergencyStop.addEventListener("click", () => command("robot/stop"));

async function command(action, data) {
  notice.textContent = "";
  try {
    const options = { method: "POST" };
    if (data) {
      options.headers = { "Content-Type": "application/json" };
      options.body = JSON.stringify(data);
    }
    const response = await fetch(`/api/${action}`, options);
    if (!response.ok) {
      const { detail } = await response.json();
      notice.textContent = typeof detail === "string" ? detail : "Check the coordinates and retry.";
    } else if (currentPlan?.selected_index != null) {
      currentPlan = null;
      predictionSummary.textContent = "Workspace control changed. Run prediction again.";
      updatePredictionControls();
    }
  } catch {
    notice.textContent = "The command could not reach GroundTruth.";
  }
}

async function predictionRequest(path, data) {
  const response = await fetch(path, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: data === undefined ? undefined : JSON.stringify(data),
  });
  const result = await response.json();
  if (!response.ok) {
    const detail = result.detail;
    const error = new Error(typeof detail === "string" ? detail : detail?.message ?? "Check the request inputs.");
    error.inferenceMs = detail?.inference_ms;
    error.model = detail?.model;
    throw error;
  }
  return result;
}

function clearPrediction() {
  currentPlan = null;
  candidateList.replaceChildren();
  predictionSummary.textContent = "";
}

async function runPrediction(path, body) {
  predictionPending = true;
  clearPrediction();
  predictionSummary.textContent = "Simulating candidate strategies…";
  updatePredictionControls();
  try {
    currentPlan = await predictionRequest(path, body);
    const { candidates, selected_index, prediction_ms, explanation } = currentPlan;
    predictionSummary.textContent = `Physics prediction · ${candidates.length} candidates · ${prediction_ms.toFixed(0)} ms`
      + (explanation ? ` — ${explanation}` : "");
    candidateList.replaceChildren(...candidates.map((candidate, index) => {
      const row = document.createElement("li");
      const title = document.createElement("strong");
      const detail = document.createElement("small");
      const valid = candidate.outcome.delivered;
      const status = index === selected_index ? "Selected" : valid ? "Valid" : "Rejected";
      title.textContent = `${candidate.strategy.name} · ${status}`;
      if (index === selected_index) title.className = "selected";
      detail.textContent = `${candidate.prediction_ms.toFixed(0)} ms`
        + (valid ? ` · ${candidate.outcome.duration_s.toFixed(2)} s simulated` : ` · ${candidate.outcome.reason}`);
      row.append(title, detail);
      return row;
    }));
  } catch (error) {
    predictionSummary.textContent = error.message;
  } finally {
    predictionPending = false;
    updatePredictionControls();
  }
}

predictionForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = new FormData(predictionForm);
  const height = fields.get("max-height");
  runPrediction("/api/plans", {
    target: fields.get("target"), destination: fields.get("destination"),
    constraints: height === "" ? {} : { max_transport_height_m: Number(height) },
  });
});

const objectLabel = (id) => ({
  blue_box: "Blue box", fragile_object: "Red object", destination: "Green zone", wall: "Wall",
})[id] ?? id;

function showContract() {
  byId("contract-panel").hidden = mission === null;
  byId("new-mission").hidden = mission === null;
  byId("instruction-label").textContent = mission ? "Edit this mission" : "Mission instruction";
  missionInput.placeholder = mission
    ? "Actually, don't lift it above 17 centimeters."
    : "Move the blue box into the green area.";
  if (!mission) return;
  const { target, destination, constraints } = mission.contract.delivery;
  const protection = Object.entries(constraints.protected_displacement_m)
    .map(([id, limit]) => `${objectLabel(id)} ≤ ${limit} m`);
  const rows = [
    ["Objective", `${objectLabel(target)} → ${objectLabel(destination)}`],
    ["Forbidden contacts", constraints.avoid_contact.map(objectLabel).join(", ") || "Default collision checks"],
    ["Max payload height", constraints.max_transport_height_m == null ? "No additional limit" : `${constraints.max_transport_height_m} m`],
    ["Max payload tilt", `${constraints.max_tilt_deg}°`],
    ["Protected displacement", protection.join(", ") || "Default 0.01 m"],
    ["Preference", constraints.prefer_shorter ? "Shortest valid route" : "Fastest valid route"],
    ["No valid strategy", "Stop and notify"],
    ["Stale plan", "Require a fresh prediction"],
  ];
  byId("mission-contract").replaceChildren(...rows.flatMap(([label, value]) => {
    const term = document.createElement("dt");
    const detail = document.createElement("dd");
    term.textContent = label;
    detail.textContent = value;
    return [term, detail];
  }));
}

missionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const instruction = missionInput.value.trim();
  if (!instruction) return;
  interpreting = true;
  clearPrediction();
  updatePredictionControls();
  interpretationStatus.textContent = "Interpreting with the local model…";
  const body = mission ? { instruction, mission_id: mission.mission_id, revision: mission.revision } : { instruction };
  try {
    mission = await predictionRequest("/api/missions/interpret", body);
    const seconds = (mission.inference_ms / 1000).toFixed(2);
    interpretationStatus.textContent = `Contract ${mission.revision} · ${mission.model} inference · ${seconds} s`;
    missionInput.value = "";
    showContract();
  } catch (error) {
    const timing = error.inferenceMs == null ? "" : ` · ${error.model} inference · ${(error.inferenceMs / 1000).toFixed(2)} s`;
    interpretationStatus.textContent = error.message + timing;
  } finally {
    interpreting = false;
    updatePredictionControls();
  }
});

byId("new-mission").addEventListener("click", () => {
  mission = null;
  missionInput.value = "";
  interpretationStatus.textContent = "";
  clearPrediction();
  showContract();
  updatePredictionControls();
  missionInput.focus();
});

predictMissionButton.addEventListener("click", () => {
  if (mission) runPrediction(`/api/missions/${mission.mission_id}/plans`, { revision: mission.revision });
});

async function refreshLanguageStatus() {
  try {
    const response = await fetch("/api/language/status", { cache: "no-store" });
    const result = await response.json();
    modelAvailable = result.available;
    byId("language-status").textContent = `${result.model} · ${result.message}`;
  } catch {
    modelAvailable = false;
    byId("language-status").textContent = "Could not check the local language model.";
  }
  updatePredictionControls();
  setTimeout(refreshLanguageStatus, 15000);
}

executeButton.addEventListener("click", async () => {
  if (!currentPlan) return;
  executionPending = true;
  updatePredictionControls();
  try {
    const result = await predictionRequest(`/api/plans/${currentPlan.id}/execute`);
    predictionSummary.textContent = `Execution accepted · ${result.strategy}`;
    currentPlan = null;
  } catch (error) {
    predictionSummary.textContent = error.message;
  } finally {
    executionPending = false;
    updatePredictionControls();
  }
});

form.addEventListener("submit", (event) => {
  event.preventDefault();
  const fields = new FormData(form);
  const target = Object.fromEntries(["x", "y", "z"].map((axis) => [axis, Number(fields.get(axis))]));
  command("robot/move", target);
});
form.addEventListener("click", (event) => {
  if (event.target.dataset.action) command(event.target.dataset.action);
});
image.addEventListener("error", () => {
  setTimeout(() => { image.src = `/video.mjpg?t=${Date.now()}`; }, 2000);
});
connect();
refreshLanguageStatus();
