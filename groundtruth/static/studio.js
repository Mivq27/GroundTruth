const byId = (id) => document.getElementById(id);
const missionInput = byId("mission-instruction");
const video = byId("video");
const wallForm = byId("wall-form");
const redForm = byId("red-form");
const objectLabels = {
  blue_box: "Blue box", fragile_object: "Red object", destination: "Green zone", wall: "Wall",
  palm: "Gripper palm", left_jaw: "Left jaw", right_jaw: "Right jaw",
};
const states = {
  running: ["Executing", "active"], paused: ["Paused", "warn"], replanning: ["Replanning", "active"],
  completed: ["Completed", "good"], blocked: ["Blocked", "bad"], stopped: ["Stopped", "warn"],
};
const presets = {
  normal: { instruction: "Move the blue box into the green area.", enabled: true, width: .38 },
  height: { instruction: "Move the blue box into the green area without lifting it above 17 centimeters.", enabled: true, width: .38 },
  adaptive: {
    instruction: "Move the blue box into the green area without lifting it above 17 centimeters. Never touch the red object.",
    enabled: false, width: .38,
  },
  blocked: { instruction: "Move the blue box into the green area without lifting it above 17 centimeters.", enabled: true, width: .92 },
};

let connected = false;
let localModel = false;
let telemetry = null;
let mission = null;
let initialPlan = null;
let continuation = null;
let viewedAttempt = "initial";
let selectedCandidate = null;
let focusPlanId = null;
let startedLocalMission = false;
let activePreset = null;
let busy = null;
let environmentBusy = false;
let manualBusy = false;
let stopPending = false;
let generation = 0;
let envKey = "";
let timelineKey = "";
let worldTime = null;
let videoRetry = null;
let continuationKey = "";

function make(tag, text, className) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  if (className) node.className = className;
  return node;
}
const label = (id) => objectLabels[id] ?? id?.replaceAll("_", " ");
function explain(reason) {
  const text = reason.replace(/\b(blue_box|fragile_object|palm|left_jaw|right_jaw)\b/g, (id) => label(id).toLowerCase());
  return text[0].toUpperCase() + text.slice(1);
}
const duration = (ms) => ms == null ? "—" : ms >= 1000 ? `${(ms / 1000).toFixed(2)} s` : `${ms.toFixed(0)} ms`;
const coords = (values) => values.map((value) => value.toFixed(3)).join(", ");
const count = (value) => value ?? "—";
const operation = () => telemetry?.execution;
const operationActive = () => ["running", "paused", "replanning"].includes(operation()?.state);
const visibleExecution = () => {
  const execution = operation();
  return execution && (!startedLocalMission || execution.plan_id === focusPlanId) ? execution : null;
};
const running = () => connected && telemetry?.simulation === "running";
const validPlan = () => initialPlan?.selected_index != null && initialPlan.workspace_revision === telemetry?.workspace_revision;
const feedback = (id, message = "", tone = "") => {
  const node = byId(id);
  node.className = `feedback ${tone}`;
  node.textContent = message;
};

async function api(path, method = "GET", body) {
  const init = { method, cache: "no-store" };
  if (body !== undefined) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(body);
  }
  let response;
  try {
    response = await fetch(path, init);
  } catch {
    throw new Error("GroundTruth could not be reached. Check the local server.");
  }
  if (response.status === 204) return null;
  const data = await response.json();
  if (!response.ok) {
    const detail = data.detail;
    const error = new Error(typeof detail === "string" ? detail : detail?.message ?? "Check the submitted inputs.");
    error.status = response.status;
    error.inferenceMs = detail?.inference_ms;
    throw error;
  }
  return data;
}

function badge(id, text, tone) {
  const node = byId(id);
  node.textContent = text;
  node.className = `status ${tone}`;
}

function setControls() {
  const active = operationActive();
  const editable = running() && !active && !busy && !environmentBusy && !manualBusy && !stopPending;
  const environmentEditable = running() && !busy && !environmentBusy && !manualBusy && !stopPending
    && !["paused", "replanning"].includes(operation()?.state);
  byId("interpret-predict").disabled = !editable || !localModel || !missionInput.value.trim();
  byId("new-mission").disabled = !editable;
  byId("load-preset").disabled = !editable;
  byId("presets").disabled = !editable;
  byId("execute-plan").disabled = !editable || !validPlan();
  byId("predict-current").hidden = !mission || validPlan();
  byId("predict-current").disabled = !editable || !mission;
  byId("structured-controls").disabled = !editable;
  byId("manual-controls").disabled = !editable;
  byId("wall-controls").disabled = !environmentEditable;
  byId("red-controls").disabled = !environmentEditable;
  byId("introduce-wall").disabled = !environmentEditable || operation()?.state !== "running"
    || operation()?.phase !== "transport" || telemetry?.world.robot.gripping !== "blue_box";
  byId("adaptive-control").hidden = activePreset !== "adaptive" || telemetry?.environment.wall_enabled !== false;
  byId("reset").disabled = !running() || Boolean(busy) || environmentBusy || manualBusy || stopPending;
  byId("emergency-stop").disabled = !running() || stopPending;
}

function renderState() {
  const actual = visibleExecution();
  const active = operationActive() ? operation() : actual;
  let display = states[active?.state] ?? ["Idle", "neutral"];
  if (busy === "interpret") display = ["Interpreting", "active"];
  else if (busy === "predict" || telemetry?.planning) display = ["Planning", "active"];
  else if (busy === "authorize") display = ["Authorizing", "active"];
  else if (!active && initialPlan?.selected_index == null && initialPlan) display = ["Blocked", "bad"];
  else if (!active && validPlan()) display = ["Ready", "good"];
  else if (!active && initialPlan && !validPlan()) display = ["Plan stale", "warn"];
  badge("mission-state", ...display);

  const selected = initialPlan?.candidates[initialPlan.selected_index];
  let caption = "A validated future is required before motion.";
  if (actual?.outcome?.reason) caption = explain(actual.outcome.reason);
  else if (actual?.state === "completed") caption = "Payload settled in the destination.";
  else if (actual?.state === "paused") caption = "Holding the payload while the tool settles.";
  else if (actual?.state === "replanning") caption = "Simulating continuations against the same contract.";
  else if (actual?.state === "running") caption = `${actual.strategy} · ${actual.phase}`;
  else if (initialPlan && !validPlan() && selected) caption = "Workspace changed. Predict the current contract again.";
  else if (selected) caption = `${selected.strategy.name} selected. Motion awaits authorization.`;
  else if (initialPlan) caption = "Execution authorization is unavailable.";
  byId("execution-caption").textContent = caption;
  setControls();
  renderMetrics();
  renderTimeline();
}

function renderMetrics() {
  const execution = visibleExecution();
  const metrics = execution ? telemetry?.live_metrics : null;
  const shown = viewedAttempt === "continuation" && continuation ? continuation : initialPlan;
  byId("metric-inference").textContent = duration(mission?.inference_ms);
  byId("metric-prediction").textContent = duration(initialPlan?.prediction_ms);
  byId("metric-replanning").textContent = duration(execution?.replan_ms);
  byId("metric-futures").textContent = count(shown?.candidates.length ?? (execution?.replan_ms != null ? execution.replan_candidate_count : null));
  byId("metric-rejected").textContent = count(shown?.candidates.filter((item) => !item.outcome.delivered).length
    ?? (execution?.replan_ms != null ? execution.rejected_futures.length : null));
  byId("metric-contacts").textContent = count(metrics?.unintended_contacts);
  byId("metric-violations").textContent = count(metrics?.contract_violations);
  byId("metric-contacts").classList.toggle("alarm", metrics?.unintended_contacts > 0);
  byId("metric-violations").classList.toggle("alarm", metrics?.contract_violations > 0);
  byId("metric-height").textContent = metrics ? `${(metrics.peak_payload_height_m * 100).toFixed(1)} cm` : "—";
  byId("live-phase").textContent = execution ? label(execution.phase) : running() ? "Idle" : "Waiting for physics";
}

function facts(rows) {
  const list = make("dl", null, "facts");
  for (const [term, value] of rows) list.append(make("dt", term), make("dd", value));
  return list;
}

function showContract() {
  const pane = byId("contract");
  byId("revision").textContent = mission ? `REV ${mission.revision}` : "";
  byId("new-mission").hidden = !(mission || initialPlan || activePreset);
  byId("instruction-label").textContent = mission ? "Add or revise a rule" : "Task instruction";
  missionInput.placeholder = mission ? "Add a restriction or revise the current objective." : "Move the blue box into the green area.";
  const delivery = mission?.contract.delivery ?? initialPlan?.request;
  if (!delivery) {
    pane.replaceChildren(make("p", "Interpret an instruction to review the objective, constraints, and preferences.", "empty"));
    return;
  }
  const controls = delivery.constraints;
  const title = make("p", null, "contract-objective");
  title.append(document.createTextNode(label(delivery.target)), make("span", "→"), document.createTextNode(label(delivery.destination)));
  const constraints = make("div", null, "contract-section");
  constraints.append(make("h3", "Mandatory constraints"), facts([
    ["Height ceiling", controls.max_transport_height_m == null ? "No added limit"
      : `${controls.transport_height_inclusive ? "≤" : "<"} ${+(controls.max_transport_height_m * 100).toFixed(3)} cm`],
    ["Maximum tilt", `${controls.max_tilt_deg}°`],
    ["Forbidden contacts", controls.avoid_contact.map(label).join(", ") || "Default collision checks"],
    ["Protected displacement", Object.entries(controls.protected_displacement_m)
      .map(([name, limit]) => `${label(name)} ≤ ${limit * 1000} mm`).join(", ") || "Default 10 mm"],
  ]));
  const policies = make("div", null, "contract-section");
  policies.append(make("h3", "Preference and conditions"));
  const policyList = make("ul", null, "policy-list");
  policyList.append(make("li", controls.prefer_shorter ? "Prefer the shortest valid route." : "Prefer the fastest valid route."),
    make("li", "Stop and notify if no valid route exists."),
    make("li", "Require a fresh prediction if the workspace changes before execution."));
  policies.append(policyList);
  pane.replaceChildren(title, constraints, policies);
}

function showFutures() {
  const shown = viewedAttempt === "continuation" ? continuation : initialPlan;
  byId("future-tabs").hidden = !continuation || !initialPlan;
  byId("initial-futures").setAttribute("aria-pressed", String(viewedAttempt === "initial"));
  byId("adaptive-futures").setAttribute("aria-pressed", String(viewedAttempt === "continuation"));
  byId("future-count").textContent = shown ? `${shown.candidates.length} evaluated` : "";
  const candidates = byId("candidates");
  if (!shown) {
    byId("prediction-summary").textContent = busy === "predict"
      ? "Simulating candidate routes…" : "Candidate routes appear here after prediction.";
    candidates.replaceChildren();
    drawTrace(null, null);
    return;
  }
  const rejected = shown.candidates.filter((candidate) => !candidate.outcome.delivered).length;
  const scope = viewedAttempt === "continuation" ? `Replan ${shown.attempt} · ` : "";
  byId("prediction-summary").textContent = `${scope}${rejected} rejected · ${duration(shown.prediction_ms)}`
    + (shown.explanation ? ` · ${shown.explanation}` : "");
  candidates.replaceChildren(...shown.candidates.map((candidate, index) => {
    const { outcome, strategy, prediction_ms: milliseconds } = candidate;
    const accepted = outcome.delivered;
    const chosen = index === shown.selected_index;
    const card = make("li", null, `candidate ${accepted ? "accepted" : "rejected"}${chosen ? " chosen" : ""}`);
    const heading = make("div", null, "candidate-title");
    heading.append(make("strong", strategy.name),
      make("span", chosen ? "Selected · Accepted" : accepted ? "Accepted" : "Rejected", `status ${accepted ? "good" : "bad"}`));
    const collisions = outcome.unintended_contacts
      .map((pair) => pair.map(label).join(" ↔ ")).join(", ");
    const foot = make("div", null, "candidate-foot");
    const inspect = make("button", "Trace", "text-button");
    inspect.type = "button";
    inspect.setAttribute("aria-label", `Inspect ${strategy.name} trace`);
    inspect.setAttribute("aria-pressed", String(index === selectedCandidate));
    inspect.addEventListener("click", () => {
      selectedCandidate = index;
      for (const other of candidates.querySelectorAll("button[aria-pressed]")) other.setAttribute("aria-pressed", String(other === inspect));
      drawTrace(candidate, shown.environment);
    });
    foot.append(make("span", `${duration(milliseconds)} · ${(outcome.max_transport_height_m * 100).toFixed(1)} cm peak · ${outcome.max_tilt_deg.toFixed(1)}° tilt`), inspect);
    const detail = make("details");
    detail.append(make("summary", "Physical measurements"), facts([
      ["Simulated time", `${outcome.duration_s.toFixed(2)} s`],
      ["Tool travel", `${outcome.travel_distance_m.toFixed(3)} m`],
      ["Peak contact force", `${outcome.max_contact_force_n.toFixed(2)} N`],
      ["Unintended force", `${outcome.max_unintended_force_n.toFixed(2)} N`],
      ["Protected displacement", Object.entries(outcome.protected_displacement_m)
        .map(([name, meters]) => `${label(name)} ${(meters * 1000).toFixed(2)} mm`).join(", ") || "—"],
      ["Violated rules", outcome.contract_violations.map(label).join(", ") || "None"],
    ]));
    card.append(heading);
    if (!accepted) card.append(make("p", explain(outcome.reason ?? "The strategy did not complete."), "reason failure"));
    card.append(make("p", `Predicted collisions: ${collisions || "none"}`, "reason"), foot, detail);
    return card;
  }));
  drawTrace(shown.candidates[selectedCandidate], shown.environment);
}

function drawTrace(candidate, environment) {
  const svg = byId("trace");
  const legend = byId("trace-legend");
  const available = Boolean(candidate?.trajectory.length);
  svg.toggleAttribute("hidden", !available);
  legend.hidden = !available;
  if (!available) {
    byId("trace-caption").textContent = "Select a future to inspect its sampled MuJoCo trajectory.";
    svg.replaceChildren();
    return;
  }
  const trajectory = candidate.trajectory;
  const failed = !candidate.outcome.delivered;
  byId("trace-caption").textContent = `${candidate.strategy.name} · ${trajectory.length} samples`
    + (failed ? " · trace ends at the failed check" : " · simulated pickup or continuation through release");
  legend.firstElementChild.classList.toggle("rejected-trace", failed);
  legend.lastElementChild.hidden = !environment.wall_enabled;
  const x = (value) => 220 + value * 236;
  const y = (value) => 88 - value * 127;
  function item(tag, attributes, content) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (content) node.textContent = content;
    return node;
  }
  const chart = [];
  function line(x1, y1, x2, y2, className) {
    chart.push(item("line", { x1, y1, x2, y2, class: className }));
  }
  for (const tick of [-.6, -.4, -.2, 0, .2, .4, .6]) {
    line(x(tick), y(.5), x(tick), y(-.5), tick ? "trace-grid" : "trace-axes");
    chart.push(item("text", { x: x(tick), y: 168, "text-anchor": "middle", class: "trace-label" }, tick.toFixed(1)));
  }
  for (const tick of [-.4, -.2, 0, .2, .4]) {
    line(x(-.72), y(tick), x(.72), y(tick), tick ? "trace-grid" : "trace-axes");
    chart.push(item("text", { x: 36, y: y(tick) + 4, "text-anchor": "end", class: "trace-label" }, tick.toFixed(1)));
  }
  chart.push(item("text", { x: 398, y: 168, class: "trace-label" }, "X (m)"),
    item("text", { x: 10, y: 17, class: "trace-label" }, "Y (m)"));
  function box(center, size, className) {
    chart.push(item("rect", {
      x: x(center[0] - size[0] / 2), y: y(center[1] + size[1] / 2),
      width: size[0] * 236, height: size[1] * 127, rx: 2, class: className,
    }));
  }
  const destination = telemetry?.world.destination;
  if (destination) box(destination.position, destination.dimensions, "trace-zone");
  if (environment.wall_enabled) box(environment.wall_center_xy, environment.wall_dimensions, "trace-obstacle");
  for (const [part, className] of [["tool", "trace-tool-line"], ["payload", `trace-payload-line${failed ? " failed" : ""}`]]) {
    chart.push(item("polyline", {
      points: trajectory.map((sample) => `${x(sample[part][0]).toFixed(1)},${y(sample[part][1]).toFixed(1)}`).join(" "),
      class: className,
    }));
  }
  const end = trajectory.at(-1).payload;
  chart.push(item("circle", { cx: x(end[0]), cy: y(end[1]), r: 4, class: `trace-end${failed ? " failed" : ""}` }));
  svg.replaceChildren(...chart);
}

function renderTimeline() {
  const execution = visibleExecution();
  const events = [...(initialPlan?.timeline ?? mission?.timeline ?? []), ...(execution?.timeline ?? [])];
  const key = JSON.stringify(events);
  if (timelineKey === key) return;
  timelineKey = key;
  byId("timeline-empty").hidden = events.length > 0;
  byId("timeline").replaceChildren(...events.map((event) => {
    const tones = { completed: "good", validated: "good", selected: "good", blocked: "bad", rejected: "bad", stopped: "warn", paused: "warn" };
    const row = make("li", null, tones[event.state]);
    const time = make("time", event.timestamp.slice(11, 23));
    time.dateTime = event.timestamp;
    time.title = event.timestamp;
    row.append(time, make("p", event.message));
    return row;
  }));
  byId("timeline").scrollTop = byId("timeline").scrollHeight;
}

function showEnvironment() {
  const { environment, world } = telemetry;
  const key = JSON.stringify(environment);
  if (envKey !== key) {
    const fields = wallForm.elements;
    fields.namedItem("enabled").checked = environment.wall_enabled;
    const [x, y] = environment.wall_center_xy;
    const [length, width, height] = environment.wall_dimensions;
    for (const [name, value] of Object.entries({ x, y, length, width, height })) fields.namedItem(name).value = value;
    envKey = key;
  }
  if (worldTime === null || world.time < worldTime) {
    const [x, y] = world.objects[1].position;
    redForm.elements.namedItem("x").value = x.toFixed(3);
    redForm.elements.namedItem("y").value = y.toFixed(3);
  }
  worldTime = world.time;
}

async function syncContinuation() {
  const execution = visibleExecution();
  if (execution?.replan_ms == null) return;
  const key = `${execution.plan_id}:${execution.replan_attempts}`;
  if (key === continuationKey) return;
  continuationKey = key;
  try {
    const result = await api("/api/execution/futures");
    if (visibleExecution()?.plan_id !== result.plan_id || continuationKey !== key) return;
    continuation = result;
    viewedAttempt = "continuation";
    selectedCandidate = result.selected_index ?? (result.candidates.length ? 0 : null);
    showFutures();
    renderState();
  } catch {
    if (continuationKey === key) continuationKey = "";
  }
}

function showTelemetry(data) {
  telemetry = data;
  const { world, simulation, video: videoStatus } = data;
  badge("physics-status", simulation === "running" ? "Running" : "Unavailable", simulation === "running" ? "good" : "bad");
  const feed = videoStatus === "streaming" && video.naturalWidth > 0;
  badge("video-status", feed ? "Live" : videoStatus === "unavailable" ? "Unavailable" : "Connecting",
    feed ? "good" : videoStatus === "unavailable" ? "bad" : "neutral");
  byId("stream-overlay").hidden = feed;
  byId("stream-overlay").textContent = videoStatus === "unavailable" ? "Video unavailable. Physics telemetry remains active." : "Connecting to simulation…";
  byId("sim-time").textContent = `t + ${world.time.toFixed(2)} s`;
  if (byId("world-state").parentElement.open) {
    byId("world-state").replaceChildren(...facts([
      ["Tool XYZ", coords(world.robot.position)], ["Tool target", coords(world.robot.target)],
      ["Jaw opening", `${(world.robot.jaw_opening * 1000).toFixed(1)} mm`],
      ["Payload grip", label(world.robot.gripping) ?? "None"],
      ...world.objects.map((object) => [label(object.name), coords(object.position)]),
      ["Contact points", world.contacts.length],
    ]).childNodes);
  }
  showEnvironment();
  renderState();
  syncContinuation();
  const execution = operation();
  if (!startedLocalMission && execution && focusPlanId !== execution.plan_id) {
    focusPlanId = execution.plan_id;
    api(`/api/plans/${execution.plan_id}`).then((plan) => {
      if (!startedLocalMission && focusPlanId === plan.id) {
        initialPlan = plan;
        if (!continuation) selectedCandidate = plan.selected_index;
        showContract();
        showFutures();
        renderState();
      }
    }).catch(() => {});
  }
}

function connect() {
  const socket = new WebSocket(`${location.protocol === "https:" ? "wss:" : "ws:"}//${location.host}/ws/state`);
  socket.onopen = () => { connected = true; };
  socket.onmessage = (event) => showTelemetry(JSON.parse(event.data));
  socket.onclose = () => {
    connected = false;
    badge("physics-status", "Disconnected", "bad");
    badge("video-status", "Reconnecting", "warn");
    byId("stream-overlay").hidden = false;
    byId("stream-overlay").textContent = "Disconnected. Reconnecting to Studio…";
    setControls();
    setTimeout(connect, 1000);
  };
}

async function checkModel() {
  try {
    const result = await api("/api/language/status");
    localModel = result.available;
    badge("language-status", result.available ? result.model : "Unavailable", result.available ? "good" : "warn");
    byId("language-status").title = result.message;
    if (!localModel && !mission && !busy) feedback("mission-feedback", `${result.message} Structured prediction remains available.`, "warn");
    if (localModel && byId("mission-feedback").classList.contains("warn") && !mission && !busy) feedback("mission-feedback");
  } catch {
    localModel = false;
    badge("language-status", "Unavailable", "warn");
  }
  setControls();
  setTimeout(checkModel, 10000);
}

function resetEvidence() {
  initialPlan = continuation = focusPlanId = selectedCandidate = null;
  viewedAttempt = "initial";
  continuationKey = "";
  showFutures();
  renderState();
}

async function predict(path, body, ticket) {
  busy = "predict";
  feedback("mission-feedback", "Simulating physical futures…");
  showFutures();
  renderState();
  const result = await api(path, "POST", body);
  if (generation !== ticket) return;
  initialPlan = result;
  focusPlanId = result.id;
  selectedCandidate = result.selected_index ?? (result.candidates.length ? 0 : null);
  showContract();
  showFutures();
  feedback("mission-feedback", result.selected_index == null
    ? result.explanation ?? "No valid future is available." : "", result.selected_index == null ? "warn" : "");
}

byId("mission-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if (byId("interpret-predict").disabled) return;
  const instruction = missionInput.value.trim();
  const body = mission ? { instruction, mission_id: mission.mission_id, revision: mission.revision } : { instruction };
  const ticket = ++generation;
  startedLocalMission = true;
  busy = "interpret";
  resetEvidence();
  feedback("mission-feedback", "Interpreting instruction with the local model…");
  try {
    const result = await api("/api/missions/interpret", "POST", body);
    if (generation !== ticket) return;
    mission = result;
    missionInput.value = "";
    showContract();
    await predict(`/api/missions/${mission.mission_id}/plans`, { revision: mission.revision }, ticket);
  } catch (error) {
    if (generation === ticket) feedback("mission-feedback", error.message
      + (error.inferenceMs != null ? ` (${duration(error.inferenceMs)} inference)` : ""), "bad");
  } finally {
    if (generation === ticket) busy = null;
    renderState();
  }
});
missionInput.addEventListener("input", setControls);

byId("predict-current").addEventListener("click", async () => {
  if (byId("predict-current").disabled) return;
  const ticket = ++generation;
  resetEvidence();
  try {
    await predict(`/api/missions/${mission.mission_id}/plans`, { revision: mission.revision }, ticket);
  } catch (error) {
    if (generation === ticket) feedback("mission-feedback", error.message, "bad");
  } finally {
    if (generation === ticket) busy = null;
    renderState();
  }
});

byId("execute-plan").addEventListener("click", async () => {
  if (byId("execute-plan").disabled) return;
  const planId = initialPlan.id;
  busy = "authorize";
  renderState();
  try {
    await api(`/api/plans/${planId}/execute`, "POST");
    feedback("mission-feedback", "Execution authorized.");
    showTelemetry(await api("/api/state"));
  } catch (error) {
    feedback("mission-feedback", error.message, "bad");
    if (error.status === 409 || error.status === 404) {
      initialPlan.workspace_revision = null;
      if (error.status === 404) feedback("mission-feedback", "The saved plan expired. Run a fresh prediction.", "warn");
    }
  } finally {
    busy = null;
    renderState();
  }
});

byId("new-mission").addEventListener("click", () => {
  startedLocalMission = true;
  mission = activePreset = null;
  missionInput.value = "";
  resetEvidence();
  showContract();
  feedback("mission-feedback");
  missionInput.focus();
});

function wallPlacement(enabled, width = .38) {
  return { wall: { enabled, center_xy: [0, 0], dimensions: [.074, width, .22] } };
}

byId("load-preset").addEventListener("click", async () => {
  if (byId("load-preset").disabled) return;
  const key = byId("presets").value;
  const preset = presets[key];
  busy = "preset";
  renderState();
  try {
    await api("/api/reset", "POST");
    await api("/api/environment", "PATCH", wallPlacement(preset.enabled, preset.width));
    startedLocalMission = true;
    mission = null;
    activePreset = key;
    missionInput.value = preset.instruction;
    resetEvidence();
    showContract();
    showTelemetry(await api("/api/state"));
    feedback("mission-feedback", "Scenario loaded. Interpret & Predict to evaluate its routes.");
    missionInput.focus();
  } catch (error) {
    feedback("mission-feedback", error.message, "bad");
  } finally {
    busy = null;
    renderState();
  }
});

async function editEnvironment(body) {
  if (environmentBusy) return;
  environmentBusy = true;
  setControls();
  try {
    await api("/api/environment", "PATCH", body);
    showTelemetry(await api("/api/state"));
    feedback("environment-feedback", "Workspace geometry updated.");
  } catch (error) {
    feedback("environment-feedback", error.message, "bad");
    if (body.wall && activePreset === "adaptive") feedback("mission-feedback", error.message, "bad");
  } finally {
    environmentBusy = false;
    renderState();
  }
}

byId("introduce-wall").addEventListener("click", () => editEnvironment(wallPlacement(true)));
wallForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const data = new FormData(wallForm);
  editEnvironment({ wall: {
    enabled: data.has("enabled"), center_xy: ["x", "y"].map((key) => Number(data.get(key))),
    dimensions: ["length", "width", "height"].map((key) => Number(data.get(key))),
  } });
});
redForm.addEventListener("submit", (event) => {
  event.preventDefault();
  const data = new FormData(redForm);
  editEnvironment({ red_center_xy: ["x", "y"].map((key) => Number(data.get(key))) });
});

byId("emergency-stop").addEventListener("click", async () => {
  if (stopPending) return;
  stopPending = true;
  if (busy === "interpret" || busy === "predict") {
    generation += 1;
    busy = null;
  }
  setControls();
  try {
    await api("/api/robot/stop", "POST");
    showTelemetry(await api("/api/state"));
    feedback("mission-feedback", "Emergency stop applied. The tool holds its position and jaw command.", "warn");
  } catch (error) {
    feedback("mission-feedback", error.message, "bad");
  } finally {
    stopPending = false;
    renderState();
  }
});

byId("reset").addEventListener("click", async () => {
  if (byId("reset").disabled) return;
  manualBusy = true;
  setControls();
  try {
    await api("/api/reset", "POST");
    activePreset = null;
    showTelemetry(await api("/api/state"));
    feedback("mission-feedback", "Startup geometry and robot state restored. Predict again before authorizing.", "warn");
  } catch (error) {
    feedback("mission-feedback", error.message, "bad");
  } finally {
    manualBusy = false;
    renderState();
  }
});

async function manual(action, body) {
  manualBusy = true;
  setControls();
  try {
    await api(`/api/robot/${action}`, "POST", body);
    showTelemetry(await api("/api/state"));
    feedback("manual-feedback");
  } catch (error) {
    feedback("manual-feedback", error.message, "bad");
  } finally {
    manualBusy = false;
    renderState();
  }
}

byId("manual-form").addEventListener("submit", (event) => {
  event.preventDefault();
  const values = new FormData(event.currentTarget);
  manual("move", Object.fromEntries(["x", "y", "z"].map((axis) => [axis, Number(values.get(axis))])));
});
byId("manual-form").addEventListener("click", (event) => {
  if (event.target.dataset.manual) manual(event.target.dataset.manual);
});
byId("structured-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  const data = new FormData(event.currentTarget);
  const height = data.get("height");
  const ticket = ++generation;
  startedLocalMission = true;
  mission = null;
  resetEvidence();
  try {
    await predict("/api/plans", {
      target: data.get("target"), destination: data.get("destination"),
      constraints: height === "" ? {} : { max_transport_height_m: Number(height) },
    }, ticket);
  } catch (error) {
    if (generation === ticket) feedback("mission-feedback", error.message, "bad");
  } finally {
    if (generation === ticket) busy = null;
    renderState();
  }
});

for (const [element, view] of [["initial-futures", "initial"], ["adaptive-futures", "continuation"]]) {
  byId(element).addEventListener("click", () => {
    viewedAttempt = view;
    const shown = view === "initial" ? initialPlan : continuation;
    selectedCandidate = shown?.selected_index ?? (shown?.candidates.length ? 0 : null);
    showFutures();
    renderState();
  });
}

video.addEventListener("error", () => {
  if (videoRetry === null) {
    videoRetry = setTimeout(() => {
      videoRetry = null;
      video.src = `/video.mjpg?t=${Date.now()}`;
    }, 2000);
  }
});

connect();
checkModel();
