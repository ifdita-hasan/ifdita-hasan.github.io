document.addEventListener("DOMContentLoaded", () => {
  if (typeof window.renderMathInElement === "function") {
    window.renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "\\[", right: "\\]", display: true },
        { left: "\\(", right: "\\)", display: false },
        { left: "$", right: "$", display: false },
      ],
      throwOnError: false,
      strict: false,
      trust: false,
    });
  }

  if (window.hljs) {
    document.querySelectorAll("pre code.language-python").forEach((el) => {
      window.hljs.highlightElement(el);
    });
  }

  document.querySelectorAll("button[data-copy-target]").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copyTarget);
      if (!target) return;
      const text = target.dataset.rawCopy !== undefined ? target.dataset.rawCopy : target.textContent;
      const orig = btn.textContent;
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const ta = document.createElement("textarea");
        ta.value = text;
        document.body.appendChild(ta);
        ta.select();
        document.execCommand("copy");
        ta.remove();
      }
      btn.textContent = "Copied";
      setTimeout(() => { btn.textContent = orig; }, 1400);
    });
  });

  // Optional hover inspection on Erdős step-function SVGs
  document.querySelectorAll("svg[data-profile-id]").forEach((svg) => {
    const dataEl = document.getElementById(svg.dataset.profileId);
    const readout = document.getElementById(svg.dataset.readoutId);
    if (!dataEl || !readout) return;
    const profile = JSON.parse(dataEl.textContent);
    const n = profile.length;
    const W = 820, H = 230, padL = 48, padR = 36, padT = 16, padB = 30;
    const pw = W - padL - padR, ph = H - padT - padB, dx = pw / n;
    const hit = svg.querySelector(".svg-hit");
    const cxLine = svg.querySelector(".cursor-x");
    const cDot = svg.querySelector(".cursor-dot");
    hit.addEventListener("mousemove", (e) => {
      const rect = svg.getBoundingClientRect();
      const sx = ((e.clientX - rect.left) / rect.width) * W;
      const i = Math.max(0, Math.min(n - 1, Math.floor(((sx - padL) / pw) * n)));
      const v = profile[i];
      const cx = padL + (i + 0.5) * dx;
      const cy = padT + ph * (1 - v);
      cxLine.setAttribute("x1", cx); cxLine.setAttribute("x2", cx); cxLine.setAttribute("visibility", "visible");
      cDot.setAttribute("cx", cx); cDot.setAttribute("cy", cy); cDot.setAttribute("visibility", "visible");
      readout.textContent = `bin ${i + 1} / ${n}: h[${i}] = ${v.toFixed(10)}`;
    });
    hit.addEventListener("mouseleave", () => {
      cxLine.setAttribute("visibility", "hidden");
      cDot.setAttribute("visibility", "hidden");
      readout.textContent = "Hover over the plot to inspect individual bin values h_i in [0, 1].";
    });
  });
});
