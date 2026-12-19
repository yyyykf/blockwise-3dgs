"use strict";

const $ = (query) => document.querySelector(query);
const cn = document.documentElement.lang === "zh-Hans";
const viewer = $("#viewer");
const frame = $(".frame");
const modal = $("dialog");
const expand = $("#expand");
const baseline = $("select");
const slider = $(".slider");
const thumbs = Array.from(document.querySelectorAll(".thumb"));
const imageBase = new URL(".", $("#right").src);
const selected = () =>
  thumbs.find((el) => el.getAttribute("aria-current") === "true");

function setSplit() {
  frame.style.setProperty("--pos", slider.value + "%");
}
slider.addEventListener("input", setSplit);

let request = 0;
async function compare(target) {
  const token = ++request;
  const mini = baseline.value === "mini";
  const name = baseline.selectedOptions[0].text;
  const { id, caption, original, mini: fast, ours } = target.dataset;
  const label = target.querySelector("span").firstChild.textContent;
  const src = (method) => new URL(id + "-" + method + ".png", imageBase).href;
  const pair = [src(baseline.value), src("blockwise")];
  frame.setAttribute("aria-busy", "true");
  // Keep the last aligned pair on screen until both new images are ready.
  try {
    await Promise.all(
      pair.map((url) => {
        const img = new Image();
        img.src = url;
        return img.decode();
      }),
    );
  } catch {
    if (token !== request) return;
    frame.removeAttribute("aria-busy");
    baseline.value = $("#left").src.endsWith("-mini.png") ? "mini" : "3dgs";
    $("#caption").textContent = cn
      ? "图片未能加载，请重试。"
      : "Could not load this pair. Please try again.";
    return;
  }
  if (token !== request) return;
  frame.removeAttribute("aria-busy");
  $("#left").src = $("#before").href = pair[0];
  $("#right").src = $("#after").href = pair[1];
  $("#left").alt = name + " · SmallCity · " + label;
  $("#right").alt = "Blockwise 3DGS · SmallCity · " + label;
  $("#baseline").textContent = name;
  $("#orig-score").textContent =
    Number(mini ? fast : original).toFixed(2) + " dB";
  $("#our-score").textContent = Number(ours).toFixed(2) + " dB";
  $(".camera b").textContent = id;
  $("#caption").textContent = caption;
  for (const thumb of thumbs) {
    const delta =
      thumb.dataset.ours - (mini ? thumb.dataset.mini : thumb.dataset.original);
    thumb.setAttribute("aria-current", String(thumb === target));
    thumb.querySelector("small").textContent =
      (delta > 0 ? "+" : "") + delta.toFixed(2) + " dB";
  }
  if (slider.value < 5 || slider.value > 95) slider.value = 50;
  setSplit();
}

let current = selected();
function selectView(target) {
  current = target;
  compare(target);
}
baseline.addEventListener("change", () => compare(current));
function showLinkedView() {
  const thumb = thumbs.find((el) => el.hash === location.hash);
  if (!thumb) return;
  selectView(thumb);
  viewer.scrollIntoView({ block: "center" });
}
window.addEventListener("hashchange", showLinkedView);
showLinkedView();
for (const thumb of thumbs) {
  thumb.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey)
      return;
    event.preventDefault();
    history.replaceState(null, "", thumb.hash);
    selectView(thumb);
  });
}
for (const a of document.querySelectorAll(".language a")) {
  a.addEventListener("click", () => {
    a.hash = location.hash;
  });
}
for (const a of document.querySelectorAll('.section a[href^="#pass"]')) {
  a.addEventListener("click", () => {
    if (a.hash === location.hash) showLinkedView();
  });
}

const expandLabel = expand.getAttribute("aria-label");
expand.addEventListener("click", () => {
  if (modal.open) return modal.close();
  modal.append(frame);
  expand.setAttribute("aria-label", cn ? "关闭" : "Close");
  modal.showModal();
  slider.focus();
});
modal.addEventListener("close", () => {
  viewer.append(frame);
  expand.setAttribute("aria-label", expandLabel);
  expand.focus({ preventScroll: true });
});
modal.addEventListener("click", (e) => {
  if (e.target === modal) modal.close();
});

document.querySelectorAll(".shell button").forEach((button) => {
  const label = button.querySelector("span");
  const original = label.textContent;
  button.addEventListener("click", async () => {
    const code = button.parentNode.querySelector("code");
    try {
      await navigator.clipboard.writeText(code.textContent);
      label.textContent = cn ? "已复制" : "Copied";
    } catch {
      const range = document.createRange();
      range.selectNodeContents(code);
      const selection = window.getSelection();
      selection.removeAllRanges();
      selection.addRange(range);
      label.textContent = cn ? "请手动复制" : "Copy selection";
    }
    setTimeout(() => {
      label.textContent = original;
    }, 1800);
  });
});

// Decorative point samples of a city grid. The comparisons above use only saved PNGs.
function randomSource(seed) {
  return () =>
    (seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0) / 4294967296;
}
function skyline() {
  const canvas = $("#city");
  const w = canvas.clientWidth,
    h = canvas.clientHeight;
  const scale = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = w * scale;
  canvas.height = h * scale;
  const ctx = canvas.getContext("2d");
  ctx.scale(scale, scale);
  const space = Math.min(490, Math.max(75, (w - Math.min(620, w * 0.63)) / 2));
  for (const side of [0, 1]) {
    const rand = randomSource(side ? 392 : 815);
    const dot = (x, y, alpha, accent, noise = 2) => {
      x += noise * (rand() - 0.5);
      y += noise * (rand() - 0.5);
      if (x < 0 || x > space || y < 0 || y > h) return;
      const r = 0.45 + 0.88 * rand();
      ctx.fillStyle = accent ? "#fb5725" : "#393f40";
      ctx.globalAlpha = Math.max(
        0,
        alpha *
          Math.min(1, 1.55 * (1 - x / space)) *
          Math.min(1, (h - y) / 36, y / 30),
      );
      ctx.beginPath();
      ctx.arc(side ? w - x : x, y, r, 0, Math.PI * 2);
      ctx.fill();
    };
    for (let i = 0; i < 3400; i++) {
      const x = rand() * space;
      const y =
        h * (0.65 + 0.19 * rand() + (0.2 * x) / space) + (x % 73) * 0.14;
      dot(x, y, 0.34 * rand(), rand() < 0.3, 9);
    }
    for (let row = 0; row < 3; row++) {
      for (let x = rand() * 28 - 15; x < space; ) {
        const width = 16 + rand() * 32;
        const height =
          (30 + rand() * h * (0.62 - 0.16 * row)) * (1 - (0.68 * x) / space);
        const foot = h * (0.56 + 0.16 * row + (0.12 * x) / space);
        const warm = rand() > 0.67;
        for (let i = 0; i < width * height * 0.18; i++) {
          const u = rand() - 0.5,
            v = rand();
          const a = (u > 0 ? 0.78 : 0.34) * (0.22 + 0.78 * rand());
          const offset = Math.abs(u) * width * 0.42;
          dot(
            x + u * width,
            foot - height * v - offset,
            a,
            warm,
            rand() > 0.91 ? 18 : 1.8,
          );
        }
        for (let i = 0; i < width * width * 0.06; i++) {
          const u = rand() - 0.5;
          dot(
            x + u * width,
            foot -
              height -
              width * 0.21 +
              (1 - 2 * Math.abs(u)) * width * 0.42 * (rand() - 0.5),
            0.31,
            warm,
          );
        }
        x += width + rand() * 16;
      }
    }
  }
}
new ResizeObserver(skyline).observe($("#city"));

document.querySelectorAll(".steps canvas").forEach((canvas, index) => {
  const c = canvas.getContext("2d"),
    rnd = randomSource(78);
  const orange = "#f95324",
    ink = "#343734";
  c.translate(315, 120);
  c.scale(2, 2);
  const line = (x, y, a, b, color = ink) => {
    c.strokeStyle = color;
    c.beginPath();
    c.moveTo(x, y);
    c.lineTo(a, b);
    c.stroke();
  };
  const cloud = (x, y, rx, ry, n, color, angle = 0) => {
    c.save();
    c.translate(x, y);
    c.rotate(angle);
    c.fillStyle = color;
    for (let j = 0; j < n; j++) {
      const a = rnd() * Math.PI * 2,
        r = Math.sqrt(rnd());
      c.globalAlpha = 0.3 + 0.7 * rnd();
      c.beginPath();
      c.arc(
        rx * r * Math.cos(a),
        ry * r * Math.sin(a),
        0.45 + rnd() * 0.8,
        0,
        Math.PI * 2,
      );
      c.fill();
    }
    c.restore();
  };
  if (index === 0) {
    for (let i = -3; i <= 3; i++) {
      line(-132, i * 14, 108, i * 14, "#d5d6cf");
      line(i * 35 - 24, 42, i * 35 + 24, -42, "#d5d6cf");
    }
    cloud(-37, 3, 63, 20, 390, ink, -0.28);
    cloud(41, 0, 57, 18, 380, orange, -0.3);
    c.setLineDash([4, 3]);
    c.strokeStyle = ink;
    c.strokeRect(-94, -30, 106, 64);
    c.strokeStyle = orange;
    c.strokeRect(-12, -34, 106, 64);
  } else if (index === 1) {
    cloud(-80, 0, 40, 19, 320, ink, -0.56);
    line(-20, 0, 20, 0);
    line(14, -6, 20, 0);
    line(14, 6, 20, 0);
    cloud(63, 14, 24, 13, 180, orange, -0.56);
    cloud(96, -14, 24, 13, 180, orange, -0.56);
  } else {
    for (let i = -3; i <= 3; i++) {
      const x = i * 30,
        y = i * i * 2 + 7;
      cloud(x, y - 7, 21, 19, 152, i > 0 ? orange : ink, i * 0.26);
      cloud(x, y + 2, 26, 12, 127, i < 0 ? ink : orange, i * 0.24);
    }
    cloud(0, -17, 33, 20, 320, orange);
    cloud(-12, -12, 27, 17, 220, ink);
    line(-117, 36, 117, 36, "#b7b8b3");
  }
});
