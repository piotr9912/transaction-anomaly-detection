const $ = (id) => document.getElementById(id),
  pct = (x) => (100 * x).toFixed(1) + "%",
  dec = (x) => x.toFixed(3);
const names = { rf: "Random Forest", iso: "Isolation Forest" };
const total = data.events.length,
  pos = data.positives[2];
let model = "rf",
  cut,
  page = 0,
  view = [],
  fixed = true;
const add = (parent, tag, value = "") => {
  let e = document.createElement(tag);
  e.textContent = value;
  parent.append(e);
  return e;
};
const div = (a, b) => (b ? a / b : 0);
function curve(key) {
  const sorted = [...data.events].sort((a, b) => b[key] - a[key]);
  let tp = 0,
    points = ["54,12"];
  sorted.forEach((v, i) => {
    tp += v.label;
    if (i === total - 1 || v[key] !== sorted[i + 1][key])
      points.push(
        (54 + (446 * tp) / pos).toFixed(2) +
          "," +
          (172 - (160 * tp) / (i + 1)).toFixed(2),
      );
  });
  return points.join(" ");
}
function svg(tag, attrs, text = "") {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  Object.entries(attrs).forEach(([k, v]) => e.setAttribute(k, v));
  e.textContent = text;
  $("chart").append(e);
  return e;
}
for (let i = 0; i <= 4; i++) {
  let x = 54 + 111.5 * i,
    y = 172 - 40 * i;
  svg("path", { d: "M54 " + y + "H500M" + x + " 12V172", stroke: "#e8eaf2" });
  svg(
    "text",
    { x, y: 190, "text-anchor": "middle", fill: "#737990", "font-size": 11 },
    i * 25 + "%",
  );
  svg(
    "text",
    { x: 45, y: y + 4, "text-anchor": "end", fill: "#737990", "font-size": 11 },
    i * 25 + "%",
  );
}
svg(
  "text",
  { x: 278, y: 212, "text-anchor": "middle", fill: "#606880", "font-size": 12 },
  "Recall",
);
svg(
  "text",
  {
    transform: "translate(10 92) rotate(-90)",
    "text-anchor": "middle",
    fill: "#606880",
    "font-size": 11,
  },
  "Precision",
);
const colors = { rf: "#6144c1", iso: "#057d79" };
for (let key of Object.keys(names))
  svg("polyline", {
    points: curve(key),
    stroke: colors[key],
    fill: "none",
    "stroke-width": 2,
  });
const dot = svg("circle", { r: 6, stroke: "#fff", "stroke-width": 2 });
$("subtitle").textContent =
  total.toLocaleString("en-US") +
  " test transactions · " +
  pos +
  " labelled anomalies · All amounts in EUR";
$("experiment").textContent =
  "Seed " +
  data.seed +
  " · Train / validation / test: " +
  data.split.join(" / ") +
  " · MLflow run IDs: " +
  Object.entries(data.runs)
    .map(([k, v]) => names[k] + " " + v)
    .join(" · ");
for (const key of Object.keys(names)) {
  const e = data.models[key].test,
    r = $("baseline").insertRow();
  for (const v of [
    names[key],
    e.threshold.toFixed(5),
    e.alerts,
    pct(e.precision),
    pct(e.recall),
    dec(e.f1),
    dec(e.ap),
    dec(e.roc_auc),
  ])
    r.insertCell().textContent = v;
}
function outcome(r) {
  return r[model] >= cut
    ? r.label
      ? "Detected"
      : "False alarms"
    : r.label
      ? "Missed"
      : "Correctly cleared";
}
function update() {
  const alerts = data.events.filter((r) => r[model] >= cut),
    n = alerts.length;
  const tp = alerts.filter((r) => r.label).length,
    precision = div(tp, n),
    recall = tp / pos;
  $("score").textContent = cut.toFixed(5);
  $("note").textContent =
    (fixed ? "Validation threshold. " : "Exploratory threshold. ") +
    (model === "iso"
      ? "Higher isolation scores indicate more unusual activity."
      : "Class score from the forest. No probability calibration.");
  $("fill").style.width = pct(n / total);
  $("load").textContent =
    pct(n / total) +
    " flagged · " +
    (n > total * 0.05 ? "Above" : "Within") +
    " the 5% review budget";
  dot.setAttribute("cx", 54 + 446 * recall);
  dot.setAttribute("cy", 172 - 160 * precision);
  dot.setAttribute("fill", colors[model]);
  dot.setAttribute("visibility", n ? "visible" : "hidden");
  $("metrics").replaceChildren();
  for (const [label, v, caption] of [
    ["Alerts", n, n - tp + " false alarms"],
    [
      "Precision",
      n ? pct(precision) : "—",
      tp + " detected out of " + n + " alerts",
    ],
    ["Recall", pct(recall), pos - tp + " anomalies missed"],
    ["F1 score", dec((2 * tp) / (pos + n)), "Balance of precision and recall"],
  ]) {
    const card = add($("metrics"), "article", label);
    add(card, "b", v);
    add(card, "span", caption);
  }
  filter();
}
function filter() {
  page = 0;
  const f = $("filter").value,
    q = $("search").value.toLowerCase();
  view = data.events
    .filter(
      (r) =>
        (f === "All transactions" ||
          (f === "All alerts" ? r[model] >= cut : outcome(r) === f)) &&
        (r.id + " " + r.account).toLowerCase().includes(q),
    )
    .sort((a, b) => b[model] - a[model]);
  draw();
}
function draw() {
  $("rows").replaceChildren();
  for (const r of view.slice(page * 10, page * 10 + 10)) {
    const tr = $("rows").insertRow();
    tr.onclick = () => inspect(r);
    add(tr.insertCell(), "button", r.id).className = "link";
    for (const v of [
      r.time.slice(0, 16).replace("T", " "),
      r.account,
      r.amount.toLocaleString("en-US", { minimumFractionDigits: 2 }),
      r[model].toFixed(5),
    ])
      tr.insertCell().textContent = v;
    const o = outcome(r);
    add(
      tr.insertCell(),
      "b",
      o === "False alarms" ? "False alarm" : o,
    ).className =
      "pill " +
      ({ Detected: "good", "False alarms": "bad", Missed: "miss" }[o] || "");
  }
  $("range").textContent = view.length
    ? 1 +
      page * 10 +
      "–" +
      Math.min(page * 10 + 10, view.length) +
      " of " +
      view.length +
      " · Select a transaction for details"
    : "No transactions in this view";
  $("prev").disabled = !page;
  $("next").disabled = (page + 1) * 10 >= view.length;
  $("export").disabled = !view.length;
}
function inspect(r) {
  $("ref").textContent = r.id + " · EUR " + r.amount.toFixed(2);
  const box = $("evidence");
  box.replaceChildren();
  add(
    box,
    "p",
    r.account +
      " → " +
      r.payee +
      " · " +
      r.time.slice(0, 16).replace("T", " ") +
      " UTC",
  );
  add(
    box,
    "p",
    "Synthetic scenario: " +
      r.scenario +
      " · Label: " +
      (r.label ? "anomaly" : "ordinary"),
  );
  add(box, "h3", names[model] + " · " + r[model].toFixed(5));
  if (model === "iso") {
    add(
      box,
      "p",
      "Isolation Forest uses average tree path length. These are input values. Select Random Forest for SHAP explanations of that model.",
    );
    data.features.forEach((f, i) => add(box, "p", f + ": " + r.features[i]));
  } else {
    add(
      box,
      "p",
      "TreeSHAP · Baseline " +
        data.base.toFixed(5) +
        " plus the contributions below gives the Random Forest score. Purple increases it, teal decreases it.",
    );
    const max = Math.max(...r.shap.map(Math.abs), 1e-8);
    r.shap
      .map((v, i) => ({ i, v }))
      .sort((a, b) => Math.abs(b.v) - Math.abs(a.v))
      .forEach(({ i, v }) => {
        const row = add(box, "div");
        row.className = "row";
        add(row, "span", data.features[i] + " · " + r.features[i]);
        add(row, "b", (v > 0 ? "+" : "") + v.toFixed(5));
        const track = add(box, "div");
        track.className = "track";
        const bar = add(track, "div");
        bar.style.width = pct(Math.abs(v) / max);
        if (v < 0) bar.className = "negative";
      });
  }
  add(
    box,
    "p",
    "Log amount uses ln(1 + EUR). Binary features use 1 for yes. Contributions describe model behaviour, not causes.",
  );
  $("detail").showModal();
}
function select(key) {
  model = key;
  fixed = true;
  cut = data.models[key].test.threshold;
  $("cut").value = cut;
  for (const k of Object.keys(names)) {
    $(k).className = k === model ? "active" : "";
    $(k).setAttribute("aria-pressed", String(k === model));
  }
  update();
}
$("rf").onclick = () => select("rf");
$("iso").onclick = () => select("iso");
$("reset").onclick = () => select(model);
$("cut").oninput = (e) => {
  fixed = false;
  cut = Number(e.target.value);
  update();
};
$("filter").onchange = filter;
$("search").oninput = filter;
$("prev").onclick = () => {
  page--;
  draw();
};
$("next").onclick = () => {
  page++;
  draw();
};
$("close").onclick = () => $("detail").close();
$("export").onclick = () => {
  const lines = [
    "id,time,account,payee,eur,model,threshold,score,label,outcome",
    ...view.map((r) =>
      [
        r.id,
        r.time,
        r.account,
        r.payee,
        r.amount.toFixed(2),
        model,
        cut,
        r[model],
        r.label,
        outcome(r),
      ].join(","),
    ),
  ];
  const a = document.createElement("a");
  a.href = URL.createObjectURL(
    new Blob([lines.join("\r\n")], { type: "text/csv" }),
  );
  a.download = "pulse-" + model + ".csv";
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
};
select("rf");
