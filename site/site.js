for (const button of document.querySelectorAll(".copy-code")) {
  button.hidden = false;
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.parentElement.querySelector("code").textContent.trimEnd());
    button.textContent = "Copied";
    setTimeout(() => (button.textContent = "Copy"), 1500);
  });
}

for (const button of document.querySelectorAll("[data-copy]")) {
  const label = button.querySelector("span");
  button.addEventListener("click", async () => {
    await navigator.clipboard.writeText(button.dataset.copy);
    label.textContent = "Copied";
    setTimeout(() => (label.textContent = "Copy"), 1500);
  });
}

const slider = document.querySelector(".sheets input");
if (slider) {
  const split = (value) => slider.parentElement.style.setProperty("--split", `${value}%`);
  slider.addEventListener("input", () => split(slider.value));
  split(slider.value);
}

if (document.body.classList.contains("slides")) {
  const slides = [...document.querySelectorAll("section")];
  const step = { ArrowRight: 1, ArrowDown: 1, PageDown: 1, " ": 1, ArrowLeft: -1, ArrowUp: -1, PageUp: -1 };
  addEventListener("keydown", (event) => {
    if (!(event.key in step)) return;
    event.preventDefault();
    const current = slides.findIndex((slide) => slide.getBoundingClientRect().bottom > innerHeight / 2);
    slides[current + step[event.key]]?.scrollIntoView();
  });
}
