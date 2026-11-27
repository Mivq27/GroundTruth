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
let currentPlan = null;
let predictionPending = false;
let executionPending = false;
let workspaceRunning = false;
let executionRunning = false;
const position = (values) => values.map((value) => value.toFixed(3)).join(", ");

function updatePredictionControls() {
  predictionControls.disabled = !workspaceRunning || predictionPending || executionPending || executionRunning;
  executeButton.disabled = currentPlan?.selected_index == null;
}

function showState({ simulation, video, world, execution }) {
  byId("physics").textContent = simulation;
  byId("time").textContent = `${world.time.toFixed(2)} s`;
  byId("video-status").textContent = video;
  workspaceRunning = simulation === "running";
  executionRunning = execution?.state === "running";
  commands.disabled = !workspaceRunning;
  byId("execution-status").textContent = execution
    ? `${execution.strategy} — ${execution.outcome?.reason ?? (
        executionRunning ? execution.phase : "Delivery completed."
      )}`
    : "";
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
    updatePredictionControls();
    setTimeout(connect, 1000);
  };
}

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
    throw new Error(typeof result.detail === "string" ? result.detail : "Check the prediction inputs.");
  }
  return result;
}

predictionForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const fields = new FormData(predictionForm);
  const height = fields.get("max-height");
  const constraints = height === "" ? {} : { max_transport_height_m: Number(height) };
  predictionPending = true;
  currentPlan = null;
  candidateList.replaceChildren();
  predictionSummary.textContent = "Simulating candidate strategies…";
  updatePredictionControls();
  try {
    currentPlan = await predictionRequest("/api/plans", {
      target: fields.get("target"), destination: fields.get("destination"), constraints,
    });
    const { candidates, selected_index, prediction_ms, explanation } = currentPlan;
    predictionSummary.textContent = `${candidates.length} candidates · ${prediction_ms.toFixed(0)} ms`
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
});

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
