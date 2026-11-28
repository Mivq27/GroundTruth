const byId = (id) => document.getElementById(id);
const missionInput = byId("mission-instruction");
const video = byId("video");
const wallForm = byId("wall-form");
const redForm = byId("red-form");
const objectLabels = {
  blue_box: "Blue box", fragile_object: "Red box", destination: "Green zone", wall: "Wall",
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
let camera = { view: "isometric", zoom: 0 };
let cameraBusy = false;
const viewport = byId("viewport");
const properties = byId("object-properties");
let sceneTool = "select";
let selectedObject = null;
let propertyKey = "";
let pointer = null;
let cameraDelta = null;
let movingCamera = false;
let previousClick = null;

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
function contactLabel(id, environment) {
  return environment?.obstacles.find((object) => object.id === id)?.name ?? label(id);
}

function destinationLabel(destination) {
  if (typeof destination === "string") return label(destination);
  if (destination.kind === "position") return `Workspace (${destination.position.join(", ")} m)`;
  const relation = { on_top: "On top of", next_to: "Next to", front_of: "In front of", behind: "Behind", between: "Between" };
  return `${relation[destination.kind]} ${destination.references
    .map((id) => contactLabel(id, telemetry?.environment)).join(" and ")}`;
}

function predictedReason(outcome, environment) {
  if (outcome.reason_code === "prediction_timeout") return "This route ran out of validation time.";
  const pairs = outcome.unintended_contacts;
  if (pairs.length) {
    const names = pairs.flat();
    const obstacle = names.find((name) => environment?.obstacles.some((object) => object.id === name))
      ?? names.find((name) => ["wall", "fragile_object"].includes(name));
    if (obstacle) return `The robot or payload would hit ${contactLabel(obstacle, environment)} on this route.`;
  }
  return explain(outcome.reason ?? "The strategy did not complete.");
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
  const wallEnabled = telemetry?.environment.wall_enabled;
  for (const button of document.querySelectorAll("[data-environment]")) {
    const action = button.dataset.environment;
    button.disabled = !environmentEditable || (["wall-left", "wall-right", "wider", "narrower"].includes(action) && !wallEnabled);
    if (action === "toggle") {
      button.textContent = wallEnabled ? "Hide wall" : "Show wall";
      button.setAttribute("aria-pressed", String(Boolean(wallEnabled)));
    }
  }
  const transporting = operation()?.state === "running" && operation()?.phase === "transport" && telemetry?.world.robot.gripping;
  byId("introduce-wall").disabled = !environmentEditable || wallEnabled !== false || !transporting;
  byId("obstacle-hint").textContent = wallEnabled === false
    ? transporting ? "Introduce the wall now to test replanning." : "With the wall hidden, introduce it during transport."
    : "";
  renderCamera();
  renderEditor(environmentEditable);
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
  const strategy = active?.strategy ?? selected?.strategy.name;
  const deliveries = mission ? [mission.contract.delivery, ...(mission.contract.next_deliveries ?? [])] : [];
  const delivery = deliveries[(actual?.step ?? 1) - 1] ?? initialPlan?.request;
  const stepCount = actual?.step_count ?? deliveries.length;
  byId("mission-objective").hidden = !delivery;
  byId("mission-objective").textContent = delivery
    ? `${stepCount > 1 ? `Step ${actual?.step ?? 1}/${stepCount} · ` : ""}${label(actual?.target ?? delivery.target)} → ${destinationLabel(actual?.destination ?? delivery.destination)}` : "";
  byId("selected-strategy").hidden = !strategy;
  byId("selected-strategy").textContent = strategy ? `Route / ${strategy}` : "";
  let caption = "";
  if (actual?.outcome?.unintended_contacts.length) {
    caption = `Live contact: ${actual.outcome.unintended_contacts[0]
      .map((id) => contactLabel(id, telemetry.environment)).join(" ↔ ")}.`;
  } else if (actual?.outcome?.reason) caption = explain(actual.outcome.reason);
  else if (actual?.failure_reason) caption = explain(actual.failure_reason);
  else if (actual?.state === "completed") caption = "Payload settled.";
  else if (actual?.state === "paused") caption = "Holding payload.";
  else if (actual?.state === "replanning") caption = actual.phase === "planning_step" ? "Predicting next step." : "Checking new routes.";
  else if (actual?.state === "running") caption = `Executing · ${actual.phase}`;
  else if (initialPlan && !validPlan() && selected) caption = "Workspace changed. Predict again in Details.";
  else if (initialPlan && !selected) caption = "No valid route.";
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
  byId("instruction-label").textContent = mission ? "Revise instruction" : "Instruction";
  missionInput.placeholder = mission ? "Revise the mission…" : "Move the blue box into the green area.";
  const delivery = mission?.contract.delivery ?? initialPlan?.request;
  if (!delivery) {
    pane.replaceChildren(make("p", "No contract.", "empty"));
    return;
  }
  const controls = delivery.constraints;
  const title = make("p", null, "contract-objective");
  title.append(document.createTextNode(label(delivery.target)), make("span", "→"),
    document.createTextNode(destinationLabel(delivery.destination)));
  const constraints = make("div", null, "contract-section");
  constraints.append(make("h3", "Mandatory constraints"), facts([
    ["Height ceiling", controls.max_transport_height_m == null ? "No added limit"
      : `${controls.transport_height_inclusive ? "≤" : "<"} ${+(controls.max_transport_height_m * 100).toFixed(3)} cm`],
    ["Maximum tilt", `${controls.max_tilt_deg}°`],
    ["Forbidden contacts", controls.avoid_all_obstacles ? "All obstacles"
      : controls.avoid_contact.map(label).join(", ") || "Default collision checks"],
    ["Protected displacement", Object.entries(controls.protected_displacement_m)
      .map(([name, limit]) => `${label(name)} ≤ ${limit * 1000} mm`).join(", ") || "Default 10 mm"],
  ]));
  const policies = make("div", null, "contract-section");
  policies.append(make("h3", "Preference and conditions"));
  const policyList = make("ul", null, "policy-list");
  policyList.append(make("li", controls.prefer_shorter ? "Prefer the shortest valid route." : "Prefer the fastest valid route."),
    make("li", "Stop and notify if no valid route exists."),
    make("li", "Require a fresh prediction if the workspace changes before execution."),
    make("li", "Try a new route after an obstacle is added during supported transport."));
  policies.append(policyList);
  pane.replaceChildren(title, constraints, policies);
  if (mission?.contract.next_deliveries?.length) {
    const queue = make("ol", null, "policy-list");
    for (const step of [delivery, ...mission.contract.next_deliveries]) {
      const item = make("li", `${label(step.target)} → ${destinationLabel(step.destination)}`);
      const rules = step.constraints;
      item.append(facts([
        ["Height", rules.max_transport_height_m == null ? "No added limit"
          : `${rules.transport_height_inclusive ? "≤" : "<"} ${+(rules.max_transport_height_m * 100).toFixed(3)} cm`],
        ["Tilt", `${rules.max_tilt_deg}°`],
        ["Avoid", rules.avoid_all_obstacles ? "All obstacles" : rules.avoid_contact.map(label).join(", ") || "Default"],
        ["Protected displacement", Object.entries(rules.protected_displacement_m)
          .map(([name, limit]) => `${label(name)} ≤ ${limit * 1000} mm`).join(", ") || "Default"],
        ["Preference", rules.prefer_shorter ? "Shortest" : "Fastest"],
      ]));
      queue.append(item);
    }
    pane.replaceChildren(queue, policies);
  }
}

function showFutures() {
  const shown = viewedAttempt === "continuation" ? continuation : initialPlan;
  byId("future-tabs").hidden = !continuation || !initialPlan;
  byId("initial-futures").setAttribute("aria-pressed", String(viewedAttempt === "initial"));
  byId("adaptive-futures").setAttribute("aria-pressed", String(viewedAttempt === "continuation"));
  byId("future-count").textContent = shown ? `${shown.candidates.length} evaluated` : "";
  byId("future-table").hidden = !shown?.candidates.length;
  const candidates = byId("candidates");
  if (!shown) {
    byId("prediction-summary").textContent = busy === "predict"
      ? "Simulating…" : "No prediction.";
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
    const row = make("tr", null, `candidate ${accepted ? "accepted" : "rejected"}${chosen ? " chosen" : ""}`);
    const description = make("td");
    description.append(make("strong", strategy.name));
    const collisions = outcome.unintended_contacts
      .map((pair) => pair.map((id) => contactLabel(id, shown.environment)).join(" ↔ ")).join(", ");
    const inspect = make("button", "↗", "text-button trace-action");
    inspect.type = "button";
    inspect.setAttribute("aria-label", `Inspect ${strategy.name} trace`);
    inspect.setAttribute("aria-pressed", String(index === selectedCandidate));
    inspect.addEventListener("click", () => {
      selectedCandidate = index;
      for (const other of candidates.querySelectorAll("button[aria-pressed]")) other.setAttribute("aria-pressed", String(other === inspect));
      drawTrace(candidate, shown.environment);
      byId("trace-panel").open = true;
      byId("trace-panel").scrollIntoView({ block: "nearest" });
    });
    const detail = make("details");
    detail.append(make("summary", "Measurements"), facts([
      ["Simulated time", `${outcome.duration_s.toFixed(2)} s`],
      ["Peak height", `${(outcome.max_transport_height_m * 100).toFixed(1)} cm`],
      ["Peak tilt", `${outcome.max_tilt_deg.toFixed(1)}°`],
      ["Tool travel", `${outcome.travel_distance_m.toFixed(3)} m`],
      ["Peak contact force", `${outcome.max_contact_force_n.toFixed(2)} N`],
      ["Unintended force", `${outcome.max_unintended_force_n.toFixed(2)} N`],
      ["Protected displacement", Object.entries(outcome.protected_displacement_m)
        .map(([name, meters]) => `${label(name)} ${(meters * 1000).toFixed(2)} mm`).join(", ") || "—"],
      ["Violated rules", outcome.contract_violations.map(label).join(", ") || "None"],
      ["Predicted contacts", collisions || "None"],
      ["Diagnostic", outcome.reason ?? "Completed"],
    ]));
    if (!accepted) description.append(make("p", predictedReason(outcome, shown.environment), "reason failure"));
    description.append(detail);
    const trace = make("td");
    trace.append(inspect);
    row.append(description, make("td", chosen ? "Selected" : accepted ? "Accepted" : "Rejected", "result-cell"),
      make("td", duration(milliseconds), "mono time-cell"), trace);
    return row;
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
  legend.lastElementChild.hidden = !environment.wall_enabled && !environment.obstacles.length;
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
  const destination = candidate.strategy.destination;
  if (destination) {
    box(destination.center_xy, destination.zone_half?.map((half) => 2 * half)
      ?? [2 * destination.tolerance, 2 * destination.tolerance], "trace-zone");
  }
  if (environment.wall_enabled) box(environment.wall_center_xy, environment.wall_dimensions, "trace-obstacle");
  for (const obstacle of environment.obstacles) {
    if (obstacle.kind === "cylinder") {
      chart.push(item("ellipse", {
        cx: x(obstacle.center_xy[0]), cy: y(obstacle.center_xy[1]),
        rx: obstacle.dimensions[0] * 118, ry: obstacle.dimensions[1] * 63.5, class: "trace-obstacle",
      }));
    } else {
      box(obstacle.center_xy, obstacle.dimensions, "trace-obstacle");
    }
  }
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
  byId("stream-overlay").textContent = videoStatus === "unavailable" ? "Video unavailable." : "Connecting…";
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
    byId("stream-overlay").textContent = "Reconnecting…";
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
  feedback("mission-feedback");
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
    ? result.explanation ?? "No valid route." : "", result.selected_index == null ? "warn" : "");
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
  feedback("mission-feedback");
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
    feedback("mission-feedback");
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
    feedback("mission-feedback", "Scenario loaded.");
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
byId("quick-environment").addEventListener("click", (event) => {
  const button = event.target.closest("[data-environment]");
  if (!button || button.disabled || !telemetry) return;
  const action = button.dataset.environment;
  const { environment, world } = telemetry;
  if (action.startsWith("red-")) {
    const [x, y] = world.objects.find((object) => object.name === "fragile_object").position;
    editEnvironment({ red_center_xy: [+(x + (action === "red-left" ? -.08 : .08)).toFixed(3), +y.toFixed(3)] });
    return;
  }
  const center = [...environment.wall_center_xy];
  const dimensions = [...environment.wall_dimensions];
  if (action === "wall-left" || action === "wall-right") {
    center[0] = +(center[0] + (action === "wall-left" ? -.08 : .08)).toFixed(3);
  }
  if (action === "wider" || action === "narrower") {
    dimensions[1] = Math.max(.06, +(dimensions[1] + (action === "narrower" ? -.12 : .12)).toFixed(3));
  }
  editEnvironment({ wall: {
    enabled: action === "toggle" ? !environment.wall_enabled : environment.wall_enabled,
    center_xy: center, dimensions,
  } });
});

function renderCamera() {
  byId("view-select").disabled = !connected || cameraBusy;
  byId("view-select").value = camera.view;
  byId("reset-view").disabled = !connected || cameraBusy;
}

async function changeCamera(action) {
  const next = { ...camera };
  if (action === "reset") Object.assign(next, { view: "isometric", zoom: 0 });
  else Object.assign(next, { view: action, zoom: 0 });
  cameraBusy = true;
  renderCamera();
  try {
    camera = await api("/api/camera", "PUT", next);
    feedback("camera-feedback");
  } catch (error) {
    feedback("camera-feedback", error.message, "bad");
  } finally {
    cameraBusy = false;
    renderCamera();
  }
}

byId("view-select").addEventListener("change", (event) => changeCamera(event.currentTarget.value));
byId("reset-view").addEventListener("click", () => changeCamera("reset"));

function editedObject() {
  return telemetry?.environment.obstacles.find((object) => object.id === selectedObject);
}

function renderEditor(editable) {
  const object = editedObject();
  properties.hidden = !object;
  byId("delete-object").disabled = !editable || !object;
  byId("object-kind").disabled = !editable;
  byId("object-name").textContent = object?.name ?? "";
  const key = JSON.stringify(object);
  if (object && key !== propertyKey) {
    const [x, y] = object.center_xy;
    const [length, width, height] = object.dimensions;
    for (const [field, value] of Object.entries({ x, y, length, width, height })) {
      properties.elements.namedItem(field).value = value;
    }
    byId("object-width-label").hidden = object.kind === "cylinder";
    byId("object-length-label").textContent = object.kind === "cylinder" ? "Diameter" : "Length";
  }
  propertyKey = key;
  for (const input of properties.elements) input.disabled = !editable;
  for (const tool of document.querySelectorAll("[data-tool]")) {
    tool.disabled = tool.dataset.tool !== "select" && (!editable || (tool.dataset.tool === "move" && !object));
    tool.setAttribute("aria-pressed", String(tool.dataset.tool === sceneTool));
  }
  const hint = byId("editor-hint");
  hint.hidden = sceneTool === "select" && !selectedObject;
  hint.textContent = sceneTool === "add"
    ? "Click a clear tabletop area to place the object."
    : sceneTool === "move" && object ? `Drag ${object.name} or click a clear tabletop destination.`
    : selectedObject ? `${object?.name ?? label(selectedObject)} selected` : "";
}

function imagePoint(event) {
  const rect = video.getBoundingClientRect();
  if (!video.naturalWidth || !rect.width || !rect.height) return null;
  const scale = Math.min(rect.width / video.naturalWidth, rect.height / video.naturalHeight);
  const width = video.naturalWidth * scale;
  const height = video.naturalHeight * scale;
  const x = (event.clientX - rect.left - (rect.width - width) / 2) / width;
  const y = (event.clientY - rect.top - (rect.height - height) / 2) / height;
  return x >= 0 && x <= 1 && y >= 0 && y <= 1 ? { x, y } : null;
}

async function queueCamera(action, dx, dy) {
  if (cameraBusy || !connected) return;
  if (cameraDelta?.action === action) {
    cameraDelta.dx += dx;
    cameraDelta.dy += dy;
  } else cameraDelta = { action, dx, dy };
  if (movingCamera) return;
  movingCamera = true;
  try {
    while (cameraDelta && !cameraBusy) {
      const next = cameraDelta;
      cameraDelta = null;
      next.dx = Math.max(-1, Math.min(1, next.dx));
      next.dy = Math.max(-1, Math.min(1, next.dy));
      await api("/api/viewport", "POST", next);
      camera.view = "free";
      renderCamera();
    }
  } catch (error) {
    feedback("camera-feedback", error.message, "bad");
  } finally {
    movingCamera = false;
  }
}

async function sceneRequest(method, path, body) {
  if (environmentBusy) return;
  environmentBusy = true;
  setControls();
  try {
    const result = await api(path, method, body);
    selectedObject = result?.id ?? null;
    sceneTool = "select";
    showTelemetry(await api("/api/state"));
    feedback("camera-feedback");
  } catch (error) {
    feedback("camera-feedback", error.message, "bad");
  } finally {
    environmentBusy = false;
    renderState();
  }
}

async function viewportClick(event, focus = false) {
  const point = imagePoint(event);
  if (!point || environmentBusy) return;
  try {
    if (sceneTool === "select" || focus) {
      const result = await api("/api/viewport", "POST", { action: focus ? "pick_focus" : "pick", ...point });
      selectedObject = result.id;
      if (focus && selectedObject) camera.view = "free";
      setControls();
      return;
    }
    const control = document.querySelector(`[data-tool="${sceneTool}"]`);
    if (control.disabled) return;
    const result = await api("/api/viewport", "POST", { action: "drop", ...point });
    const center_xy = result.position.slice(0, 2).map((value) => +value.toFixed(3));
    const object = editedObject();
    if (sceneTool === "move" && object) {
      await sceneRequest("PUT", `/api/scene/objects/${object.id}`, { center_xy, dimensions: object.dimensions });
    } else if (sceneTool === "add") {
      const kind = byId("object-kind").value;
      const dimensions = { box: [.12, .12, .12], wall: [.06, .25, .18], cylinder: [.12, .12, .16] }[kind];
      await sceneRequest("POST", "/api/scene/objects", { kind, center_xy, dimensions });
    }
  } catch (error) {
    feedback("camera-feedback", error.message, "bad");
  }
}

for (const button of document.querySelectorAll("[data-tool]")) {
  button.addEventListener("click", () => { sceneTool = button.dataset.tool; setControls(); });
}
byId("delete-object").addEventListener("click", () => {
  if (editedObject()) sceneRequest("DELETE", `/api/scene/objects/${selectedObject}`);
});
properties.addEventListener("submit", (event) => {
  event.preventDefault();
  const object = editedObject();
  if (!object) return;
  const data = new FormData(properties);
  const value = (name) => Number(data.get(name));
  sceneRequest("PUT", `/api/scene/objects/${object.id}`, {
    center_xy: [value("x"), value("y")],
    dimensions: [value("length"), value(object.kind === "cylinder" ? "length" : "width"), value("height")],
  });
});
viewport.addEventListener("contextmenu", (event) => event.preventDefault());
video.draggable = false;
viewport.addEventListener("pointerdown", (event) => {
  if (!imagePoint(event) || pointer) return;
  event.preventDefault();
  viewport.focus({ preventScroll: true });
  viewport.setPointerCapture(event.pointerId);
  pointer = { id: event.pointerId, button: event.button, x: event.clientX, y: event.clientY };
});
viewport.addEventListener("pointermove", (event) => {
  if (pointer?.id !== event.pointerId || pointer.button === 0) return;
  const height = video.clientHeight || 1;
  const dx = (event.clientX - pointer.x) / height;
  const dy = (event.clientY - pointer.y) / height;
  pointer.x = event.clientX;
  pointer.y = event.clientY;
  queueCamera(pointer.button === 2 ? "orbit" : "pan", dx, dy);
});
viewport.addEventListener("pointerup", (event) => {
  if (pointer?.id !== event.pointerId) return;
  if (pointer.button === 0) {
    const click = { time: performance.now(), x: event.clientX, y: event.clientY };
    const focus = sceneTool === "select" && previousClick && click.time - previousClick.time < 400
      && Math.hypot(click.x - previousClick.x, click.y - previousClick.y) < 6;
    previousClick = focus ? null : click;
    viewportClick(event, Boolean(focus));
  }
  pointer = null;
});
viewport.addEventListener("lostpointercapture", () => { pointer = null; });
viewport.addEventListener("wheel", (event) => {
  if (!imagePoint(event)) return;
  event.preventDefault();
  queueCamera("zoom", 0, Math.max(-.15, Math.min(.15, event.deltaY * .0007)));
}, { passive: false });
viewport.addEventListener("keydown", async (event) => {
  if (event.key === "Home") {
    event.preventDefault();
    changeCamera("reset");
  } else if (event.key.toLowerCase() === "f" && selectedObject) {
    event.preventDefault();
    try {
      await api("/api/viewport", "POST", { action: "focus", object_id: selectedObject });
      camera.view = "free";
      renderCamera();
    } catch (error) {
      feedback("camera-feedback", error.message, "bad");
    }
  }
});

byId("demo-mode").addEventListener("click", (event) => {
  const enabled = document.body.classList.toggle("demo-mode");
  event.currentTarget.setAttribute("aria-pressed", String(enabled));
  for (const panel of document.querySelectorAll("[data-review]")) panel.open = !enabled;
});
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
    feedback("mission-feedback", "Stopped. Tool position held.", "warn");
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
    feedback("mission-feedback", "Workspace reset.");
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

setControls();
api("/api/camera").then((view) => {
  if (!cameraBusy) camera = view;
  renderCamera();
}).catch(() => {});
connect();
checkModel();
