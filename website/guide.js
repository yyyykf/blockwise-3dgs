"use strict";

document.querySelectorAll(".shell button").forEach((button) => {
  const cn = document.documentElement.lang === "zh-Hans";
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

const views = document.getElementById("views");
if (views) {
  const schedule = views.closest(".schedule");
  const chinese = document.documentElement.lang === "zh-Hans";
  const format = (n) => n.toLocaleString("en-US");
  const update = () => {
    const count = views.valueAsNumber;
    const ok = views.validity.valid;
    for (const cell of schedule.querySelectorAll("[data-passes]")) {
      const passes = cell.dataset.passes;
      cell.textContent = ok && passes !== "—"
        ? passes.split(", ").map((pass) => format(Number(pass) * count)).join(" · ")
        : "—";
    }
    const message = chinese
      ? "请输入 2 到 10,000,000 之间的整数。"
      : "Enter a whole number from 2 to 10,000,000.";
    const summary = chinese
      ? "每个基础轮次的更新步数为 "
      : "Base updates per pass · ";
    schedule.querySelector("output").textContent = ok ? summary + format(count) : message;
  };
  views.closest("label").hidden = false;
  views.addEventListener("input", update);
  update();
}
