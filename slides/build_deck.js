/**
 * Builds slides/QAPINN_deck.pptx
 *
 *   node slides/build_deck.js
 *
 * Palette is deliberately the same one the report figures use, so a chart on a
 * slide and the same chart in the report read as one system.
 */
const pptxgen = require("pptxgenjs");
const path = require("path");
const fs = require("fs");

const ROOT = path.resolve(__dirname, "..");
const FIG = (n) => path.join(ROOT, "figures", n);

// -- design tokens ----------------------------------------------------------
const DARK = "10162F";      // midnight base
const DARK2 = "1B2450";     // raised surface on dark
const LIGHT = "FFFFFF";
const CARD = "F1F4FA";      // subtle tint for cards on light
const BLUE = "2A78D6";      // series 1 (matches figures)
const AQUA = "1BAF7A";      // series 3
const ORANGE = "EB6834";    // series 2 — reserved for negative/limitation content
const AMBER = "EDA100";     // series 4
const INK = "0B0B0B";
const INK2 = "52514E";
const PALE = "C9D2E8";      // muted text on dark

const H = "Cambria";        // serif headers
const B = "Calibri";        // sans body

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";           // 13.3 x 7.5 in
pres.author = "WISER-BQP-26";
pres.title = "Quantum-Assisted PINNs";

const W = 13.3, HGT = 7.5, M = 0.7;

// -- helpers ----------------------------------------------------------------
function darkSlide() {
  const s = pres.addSlide();
  s.background = { color: DARK };
  return s;
}
function lightSlide() {
  const s = pres.addSlide();
  s.background = { color: LIGHT };
  return s;
}
function title(s, text, opts = {}) {
  s.addText(text, {
    x: M, y: opts.y ?? 0.45, w: W - 2 * M, h: 1.05,
    fontFace: H, fontSize: opts.size ?? 32, bold: true,
    color: opts.color ?? INK, margin: 0, valign: "middle",
  });
}
function kicker(s, text, color) {
  s.addText(text.toUpperCase(), {
    x: M, y: 0.22, w: W - 2 * M, h: 0.3, fontFace: B, fontSize: 11.5,
    bold: true, charSpacing: 2, color: color ?? BLUE, margin: 0,
  });
}
/** The deck's motif: a numbered disc. Repeated on every content slide. */
function disc(s, n, x, y, color, size = 0.46) {
  s.addShape(pres.ShapeType.ellipse, {
    x, y, w: size, h: size, fill: { color },
  });
  s.addText(String(n), {
    x, y, w: size, h: size, fontFace: B, fontSize: 13.5, bold: true,
    color: LIGHT, align: "center", valign: "middle", margin: 0,
  });
}
function card(s, x, y, w, h, fill) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.08, fill: { color: fill ?? CARD },
    shadow: { type: "outer", angle: 90, blur: 10, offset: 2, opacity: 0.10, color: "000000" },
  });
}
function stat(s, value, label, x, y, w, color) {
  s.addText(value, {
    x, y, w, h: 1.0, fontFace: H, fontSize: 48, bold: true, color,
    align: "center", valign: "middle", margin: 0,
  });
  s.addText(label, {
    x, y: y + 0.98, w, h: 0.7, fontFace: B, fontSize: 12, color: INK2,
    align: "center", valign: "top", margin: 0,
  });
}

// ===========================================================================
// 1 — Title
// ===========================================================================
{
  const s = darkSlide();
  // Motif echo: a row of discs sized like a decaying spectrum.
  const sizes = [0.62, 0.5, 0.4, 0.32, 0.25, 0.19, 0.14];
  let x = M;
  sizes.forEach((sz, i) => {
    s.addShape(pres.ShapeType.ellipse, {
      x, y: 1.35 - sz / 2, w: sz, h: sz,
      fill: { color: i < 3 ? BLUE : AQUA, transparency: i * 10 },
    });
    x += sz + 0.16;
  });

  s.addText("Frequency Is the Whole Story", {
    x: M, y: 2.0, w: W - 2 * M, h: 1.1, fontFace: H, fontSize: 46, bold: true,
    color: LIGHT, margin: 0,
  });
  s.addText("When a quantum layer helps a physics-informed neural network — and why it usually does not", {
    x: M, y: 3.15, w: 10.4, h: 0.9, fontFace: B, fontSize: 18, color: PALE, margin: 0,
  });
  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 4.5, w: 5.9, h: 0.72, rectRadius: 0.1, fill: { color: DARK2 },
  });
  s.addText("A data re-uploading circuit IS a Fourier series", {
    x: M + 0.25, y: 4.5, w: 5.5, h: 0.72, fontFace: B, fontSize: 14, bold: true,
    color: AQUA, valign: "middle", margin: 0,
  });
  s.addText("WISER / BQP Challenge  ·  Quantum-Assisted PINNs for CFD", {
    x: M, y: 6.35, w: 9, h: 0.4, fontFace: B, fontSize: 12.5, color: PALE, margin: 0,
  });
  s.addNotes("Thesis: the quantum layer's effect on a PINN is entirely a statement about which Fourier frequencies it can represent. That single fact predicts both when it helps and when it hurts.");
}

// ===========================================================================
// 2 — The question
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "The question");
  title(s, "What does the quantum layer actually change?");

  const items = [
    ["Wrong question", "Tune a hybrid model until it beats a PINN on one benchmark, then report the win.", ORANGE],
    ["Our question", "What does inserting a variational circuit structurally change about learning — and can we predict it in advance?", BLUE],
    ["Why it matters", "A prediction that can fail is worth more than a benchmark that cannot.", AQUA],
  ];
  let y = 1.75;
  items.forEach(([head, body, col], i) => {
    card(s, M, y, W - 2 * M, 1.35);
    disc(s, i + 1, M + 0.35, y + 0.45, col);
    s.addText(head, {
      x: M + 1.05, y: y + 0.22, w: 3.0, h: 0.42, fontFace: B, fontSize: 15,
      bold: true, color: col, margin: 0, valign: "middle",
    });
    s.addText(body, {
      x: M + 4.0, y: y + 0.22, w: W - 2 * M - 4.4, h: 0.95, fontFace: B,
      fontSize: 14, color: INK2, margin: 0, valign: "middle",
    });
    y += 1.6;
  });
  s.addNotes("We deliberately set up an experiment that could refute our own thesis.");
}

// ===========================================================================
// 3 — The core theorem
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "The mechanism");
  title(s, "The circuit is a Fourier series");

  card(s, M, 1.65, 7.3, 2.55, CARD);
  s.addText("f(x)  =  Σ  c(θ)  e^(iωx)          ω ∈ Ω", {
    x: M + 0.4, y: 1.95, w: 6.6, h: 0.55, fontFace: "Cambria", fontSize: 21,
    bold: true, color: INK, margin: 0,
  });
  s.addText("Ω  =  { Σⱼ mⱼ λⱼ   :   mⱼ ∈ {−L, …, L} }", {
    x: M + 0.4, y: 2.6, w: 6.6, h: 0.55, fontFace: "Cambria", fontSize: 21,
    bold: true, color: BLUE, margin: 0,
  });
  s.addText("λⱼ = encoding scales · L = re-uploading depth", {
    x: M + 0.4, y: 3.2, w: 6.6, h: 0.4, fontFace: B, fontSize: 12.5, color: INK2, margin: 0,
  });
  s.addText("Computable before training. Verified against brute-force enumeration and against the trained model's own FFT.", {
    x: M + 0.4, y: 3.58, w: 6.6, h: 0.5, fontFace: B, fontSize: 12, italic: true,
    color: INK2, margin: 0,
  });

  const facts = [
    ["θ moves coefficients only", "The variational parameters cannot create a frequency outside Ω.", BLUE],
    ["Encoding sets the range", "λⱼ = 1 → Ω grows linearly in qubits.  λⱼ = 2^(j−1) → exponentially.", AQUA],
  ];
  let y = 1.65;
  facts.forEach(([head, body, col]) => {
    card(s, 8.35, y, W - 8.35 - M, 1.2);
    s.addText(head, {
      x: 8.6, y: y + 0.15, w: 3.6, h: 0.4, fontFace: B, fontSize: 14, bold: true,
      color: col, margin: 0,
    });
    s.addText(body, {
      x: 8.6, y: y + 0.55, w: 3.6, h: 0.6, fontFace: B, fontSize: 12, color: INK2, margin: 0,
    });
    y += 1.35;
  });

  s.addText("Schuld, Sweke & Meyer (2021), specialised to our ansatz", {
    x: M, y: 4.45, w: 7.3, h: 0.35, fontFace: B, fontSize: 11, color: INK2, margin: 0,
  });
  s.addNotes("Everything downstream — qubit count, depth, encoding, entanglement, measurement — is a statement about Omega or about the coefficient map.");
}

// ===========================================================================
// 4 — The two-sided prediction
// ===========================================================================
{
  const s = darkSlide();
  kicker(s, "The prediction", AQUA);
  title(s, "One fact, two opposite consequences", { color: LIGHT });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 1.68, w: W - 2 * M, h: 0.85, rectRadius: 0.1, fill: { color: DARK2 },
  });
  s.addText("A PDE residual of order p multiplies mode ω by ω^p  →  errors at high ω are amplified", {
    x: M + 0.3, y: 1.68, w: W - 2 * M - 0.6, h: 0.85, fontFace: B, fontSize: 16,
    bold: true, color: LIGHT, valign: "middle", margin: 0,
  });

  const cols = [
    ["P1 — Necessity", "If the solution contains mode k* and k* ∉ Ω, that coefficient is unreachable. The residual keeps an irreducible floor and accuracy collapses.", "Predicts a sharp cliff exactly at Ω_max.", AQUA],
    ["P2 — Harm", "If the solution is smooth but Ω reaches far past its bandwidth, every spurious high-ω coefficient is penalised by ω^p. Wide support is actively harmful.", "Predicts the quantum layer loses on diffusive problems.", ORANGE],
  ];
  cols.forEach(([head, body, punch, col], i) => {
    const x = M + i * ((W - 2 * M) / 2 + 0.15);
    const w = (W - 2 * M) / 2 - 0.15;
    s.addShape(pres.ShapeType.roundRect, {
      x, y: 2.75, w, h: 3.1, rectRadius: 0.1, fill: { color: DARK2 },
    });
    disc(s, i + 1, x + 0.3, 3.0, col);
    s.addText(head, {
      x: x + 0.95, y: 3.0, w: w - 1.2, h: 0.46, fontFace: B, fontSize: 17, bold: true,
      color: col, valign: "middle", margin: 0,
    });
    s.addText(body, {
      x: x + 0.3, y: 3.65, w: w - 0.6, h: 1.35, fontFace: B, fontSize: 13.5,
      color: PALE, margin: 0,
    });
    s.addText(punch, {
      x: x + 0.3, y: 5.0, w: w - 0.6, h: 0.7, fontFace: B, fontSize: 13,
      bold: true, italic: true, color: LIGHT, margin: 0,
    });
  });
  s.addText("Both sides are tested. Most QAPINN work tests only the first.", {
    x: M, y: 6.15, w: W - 2 * M, h: 0.4, fontFace: B, fontSize: 13, color: PALE, margin: 0,
  });
  s.addNotes("This is the heart of the talk. P2 is the part almost nobody reports, and it is what we mostly observe.");
}

// ===========================================================================
// 5 — What we built
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Method");
  title(s, "Four PDEs, four models");

  const pdes = [
    ["Heat 1D", "spectrum is an input we choose"],
    ["Helmholtz 2D", "canonical spectral-bias test"],
    ["Burgers 1D", "broadband, thin internal layer"],
    ["Kovasznay 2D", "steady Navier–Stokes, exact solution"],
  ];
  s.addText("Benchmarks", {
    x: M, y: 1.66, w: 5.6, h: 0.4, fontFace: B, fontSize: 15, bold: true, color: BLUE, margin: 0,
  });
  let y = 2.05;
  pdes.forEach(([n, d]) => {
    card(s, M, y, 5.6, 0.82);
    s.addText(n, { x: M + 0.25, y: y + 0.08, w: 2.3, h: 0.35, fontFace: B, fontSize: 13.5, bold: true, color: INK, margin: 0 });
    s.addText(d, { x: M + 0.25, y: y + 0.42, w: 5.1, h: 0.33, fontFace: B, fontSize: 11.5, color: INK2, margin: 0 });
    y += 0.95;
  });

  s.addText("Models", {
    x: 7.0, y: 1.66, w: 5.6, h: 0.4, fontFace: B, fontSize: 15, bold: true, color: AQUA, margin: 0,
  });
  const models = [
    ["PINN (standard)", "4 × 50 tanh baseline", CARD],
    ["PINN (param-matched)", "same knob count as the QAPINN", CARD],
    ["Fourier-feature PINN", "given the circuit's OWN frequency set", "DCEFE6"],
    ["QAPINN", "variational circuit → MLP head", CARD],
  ];
  y = 2.05;
  models.forEach(([n, d, fill]) => {
    card(s, 7.0, y, W - 7.0 - M, 0.82, fill);
    s.addText(n, { x: 7.25, y: y + 0.08, w: 4.2, h: 0.35, fontFace: B, fontSize: 13.5, bold: true, color: INK, margin: 0 });
    s.addText(d, { x: 7.25, y: y + 0.42, w: 5.2, h: 0.33, fontFace: B, fontSize: 11.5, color: INK2, margin: 0 });
    y += 0.95;
  });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 5.95, w: W - 2 * M, h: 0.85, rectRadius: 0.1, fill: { color: DARK },
  });
  s.addText("The circuit IS a Fourier series — so comparing only against a plain MLP measures the value of an oscillatory basis, not of quantum computation.", {
    x: M + 0.3, y: 5.95, w: W - 2 * M - 0.6, h: 0.85, fontFace: B, fontSize: 13.5,
    color: LIGHT, valign: "middle", margin: 0,
  });
  s.addNotes("The highlighted Fourier-feature control is the one most QAPINN papers omit, and it changes the interpretation of every result.");
}

// ===========================================================================
// 6 — Verification as a gate
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Trustworthiness");
  title(s, "Verification is a gate, not a footnote");

  stat(s, "1e−10", "every ansatz matched against\nPennyLane default.qubit", M, 1.85, 3.6, BLUE);
  stat(s, "82", "tests passing, run before\nany compute was spent", M + 3.95, 1.85, 3.6, AQUA);
  stat(s, "2", "independent simulators\ncross-checked (Qiskit)", M + 7.9, 1.85, 3.6, AMBER);

  const checks = [
    "Every PDE residual verified to vanish on its own exact solution (< 1e−8) before training",
    "Burgers reference generated here by Cole–Hopf quadrature, then validated by finite differences AND against the inviscid characteristic solution",
    "The trained circuit's empirical FFT asserted to lie inside the predicted support Ω",
    "Each analysis function tested against an analytically known answer",
  ];
  card(s, M, 3.95, W - 2 * M, 2.4);
  let y = 4.15;
  checks.forEach((c, i) => {
    s.addShape(pres.ShapeType.ellipse, { x: M + 0.32, y: y + 0.08, w: 0.2, h: 0.2, fill: { color: AQUA } });
    s.addText(c, {
      x: M + 0.72, y, w: W - 2 * M - 1.1, h: 0.52, fontFace: B, fontSize: 13,
      color: INK2, margin: 0, valign: "middle",
    });
    y += 0.56;
  });
  s.addNotes("A sign error in a residual does not crash — it just converges to the wrong function. So all of this runs first.");
}

// ===========================================================================
// 7 — Headline result: heat equation
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Result — P2 confirmed", ORANGE);
  title(s, "On smooth problems, the quantum layer loses");

  s.addText("Heat equation, u_t = α u_xx  ·  mean over 3 seeds", {
    x: M, y: 1.38, w: 8, h: 0.35, fontFace: B, fontSize: 13, color: INK2, margin: 0,
  });

  stat(s, "44×", "worse than a standard PINN\n7.1e−2  vs  1.6e−3", M, 1.95, 3.7, ORANGE);
  stat(s, "25×", "worse than a param-matched PINN\nat the SAME 1.3k parameters", M + 4.0, 1.95, 3.7, ORANGE);
  stat(s, "14×", "slower to train\n894 s  vs  64 s", M + 8.0, 1.95, 3.7, ORANGE);

  card(s, M, 4.3, W - 2 * M, 1.5);
  s.addText("Why — and it was predicted", {
    x: M + 0.35, y: 4.45, w: 5, h: 0.4, fontFace: B, fontSize: 14, bold: true, color: INK, margin: 0,
  });
  s.addText("Diffusion damps mode k like e^(−αk²π²t), so the solution is smooth. But the residual multiplies mode k by αk², and the loss by α²k⁴. Every high-frequency coefficient the circuit can express is punished. The parameter-matched comparison rules out “too few knobs”, and the Fourier control rules out “bad basis”.", {
    x: M + 0.35, y: 4.85, w: W - 2 * M - 0.7, h: 0.85, fontFace: B, fontSize: 13,
    color: INK2, margin: 0,
  });
  s.addText("This is P2, measured: wide frequency support is not neutral — it is a liability.", {
    x: M, y: 6.0, w: W - 2 * M, h: 0.45, fontFace: B, fontSize: 14.5, bold: true,
    italic: true, color: ORANGE, margin: 0,
  });
  s.addNotes("The QAPINN has the fewest parameters of any model here and still cannot convert that into accuracy — parameter efficiency is real, accuracy efficiency is not.");
}

// ===========================================================================
// 8 — The decisive experiment: one prediction confirmed, one refuted
// ===========================================================================
{
  const s = darkSlide();
  kicker(s, "The falsifiable test", AQUA);
  title(s, "We predicted two things. One was wrong.", { color: LIGHT });

  s.addText("Heat equation, a SINGLE spatial mode k we choose, with a linear read-out so the model is exactly band-limited to \u03a9.", {
    x: M, y: 1.55, w: W - 2 * M, h: 0.45, fontFace: B, fontSize: 13.5, color: PALE, margin: 0,
  });

  // Confirmed
  s.addShape(pres.ShapeType.roundRect, { x: M, y: 2.1, w: 5.85, h: 3.5, rectRadius: 0.1, fill: { color: DARK2 } });
  s.addText("P2 CONFIRMED — excess support harms", {
    x: M + 0.3, y: 2.28, w: 5.3, h: 0.4, fontFace: B, fontSize: 14.5, bold: true, color: AQUA, margin: 0,
  });
  s.addText("Same target (k = 2). Widen \u03a9 only:", {
    x: M + 0.3, y: 2.72, w: 5.3, h: 0.35, fontFace: B, fontSize: 12.5, color: PALE, margin: 0,
  });
  const rows2 = [["\u03a9max = 4  (29 par)", "0.13"], ["\u03a9max = 8  (45 par)", "0.12"], ["\u03a9max = 28 (67 par)", "0.93"]];
  let yy = 3.15;
  rows2.forEach(([a, b], i) => {
    s.addText(a, { x: M + 0.35, y: yy, w: 3.5, h: 0.42, fontFace: B, fontSize: 13, color: LIGHT, valign: "middle", margin: 0 });
    s.addText(b, { x: M + 3.9, y: yy, w: 1.6, h: 0.42, fontFace: "Cambria", fontSize: 16, bold: true,
                   color: i === 2 ? ORANGE : PALE, align: "right", valign: "middle", margin: 0 });
    yy += 0.5;
  });
  s.addText("The widest support is also the LARGEST model — and 8\u00d7 worse on an easier target. Not capacity: the \u03c9^2p residual penalty.", {
    x: M + 0.3, y: 4.7, w: 5.3, h: 0.8, fontFace: B, fontSize: 11.5, italic: true, color: PALE, margin: 0,
  });

  // Refuted
  s.addShape(pres.ShapeType.roundRect, { x: M + 6.15, y: 2.1, w: 5.85, h: 3.5, rectRadius: 0.1, fill: { color: DARK2 } });
  s.addText("P1 REFUTED — no cliff at \u03a9max", {
    x: M + 6.45, y: 2.28, w: 5.3, h: 0.4, fontFace: B, fontSize: 14.5, bold: true, color: ORANGE, margin: 0,
  });
  s.addText("At k = 5, both circuits fail completely:", {
    x: M + 6.45, y: 2.72, w: 5.3, h: 0.35, fontFace: B, fontSize: 12.5, color: PALE, margin: 0,
  });
  const rows1 = [["\u03a9max = 4   (k OUTSIDE)", "1.01"], ["\u03a9max = 8   (k INSIDE)", "1.07"]];
  yy = 3.15;
  rows1.forEach(([a, b]) => {
    s.addText(a, { x: M + 6.5, y: yy, w: 3.5, h: 0.42, fontFace: B, fontSize: 13, color: LIGHT, valign: "middle", margin: 0 });
    s.addText(b, { x: M + 10.05, y: yy, w: 1.6, h: 0.42, fontFace: "Cambria", fontSize: 16, bold: true, color: ORANGE, align: "right", valign: "middle", margin: 0 });
    yy += 0.5;
  });
  s.addText("rel. L\u00b2 \u2248 1 means no better than predicting zero. The circuit CAN represent sin(5s) — it cannot be optimised onto it.", {
    x: M + 6.45, y: 4.2, w: 5.3, h: 0.8, fontFace: B, fontSize: 11.5, italic: true, color: PALE, margin: 0,
  });

  s.addShape(pres.ShapeType.roundRect, { x: M, y: 5.85, w: W - 2 * M, h: 0.85, rectRadius: 0.1, fill: { color: AMBER } });
  s.addText("Invoking the data re-uploading theorem as an expressivity budget predicts the WRONG failure point.", {
    x: M + 0.3, y: 5.85, w: W - 2 * M - 0.6, h: 0.85, fontFace: B, fontSize: 14, bold: true,
    color: DARK, valign: "middle", margin: 0,
  });
  s.addNotes("We designed this to be able to refute us, and it did. Membership in Omega is necessary but nowhere near sufficient - the coefficient map is what binds.");
}

// ===========================================================================
// 9 — Barren plateaus (with figure)
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Result — trainability");
  title(s, "Entanglement sets gradient decay, not locality");

  // Native chart rather than an image: it survives import to Google Slides as an
  // editable object, and reads from the same JSON the report figure uses.
  const bpath = path.join(ROOT, "results", "barren_study.json");
  if (fs.existsSync(bpath)) {
    const bp = JSON.parse(fs.readFileSync(bpath, "utf8"));
    const series = [
      ["local Z0, no entangler", "z0|none|L4", AQUA],
      ["global Z^n, no entangler", "z0|none|L4".replace("z0", "global_z"), ORANGE],
      ["local Z0, ring CNOT", "z0|ring|L4", BLUE],
      ["global Z^n, ring CNOT", "global_z|ring|L4", AMBER],
    ];
    const data = series.map(([name, key]) => {
      const rows = bp.rows.filter((r) => r.key === key).sort((a, b) => a.n_qubits - b.n_qubits);
      return { name, labels: rows.map((r) => String(r.n_qubits)), values: rows.map((r) => r.var_mean) };
    });
    s.addChart(pres.ChartType.line, data, {
      x: M, y: 1.72, w: 7.0, h: 4.6,
      chartColors: series.map(([, , c]) => c),
      lineSize: 3, lineSmooth: false,
      showLegend: true, legendPos: "b", legendFontSize: 10, legendColor: INK2,
      valAxisLogScaleBase: 10,
      catAxisTitle: "number of qubits n", showCatAxisTitle: true,
      catAxisTitleColor: INK2, catAxisTitleFontSize: 11,
      valAxisTitle: "Var[grad]", showValAxisTitle: true,
      valAxisTitleColor: INK2, valAxisTitleFontSize: 11,
      catAxisLabelColor: INK2, valAxisLabelColor: INK2,
      catAxisLabelFontSize: 10, valAxisLabelFontSize: 10,
      valGridLine: { color: "E3E6EE", size: 1 }, catGridLine: { style: "none" },
    });
  }

  s.addText("Fitted b in Var ~ 2^(−bn)", {
    x: 8.2, y: 1.72, w: 4.4, h: 0.4, fontFace: B, fontSize: 14, bold: true, color: INK, margin: 0,
  });
  const bs = [
    ["local Z₀, no entangler", "0.33", AQUA],
    ["local Z₀, all-to-all", "0.88", BLUE],
    ["local Z₀, ring CNOT", "1.08", AMBER],
    ["global Z⊗ⁿ, ring CNOT", "1.10", AMBER],
    ["global Z⊗ⁿ, no entangler", "1.71", ORANGE],
  ];
  let y = 2.22;
  bs.forEach(([label, b, col]) => {
    card(s, 8.2, y, 4.4, 0.62);
    s.addText(label, { x: 8.4, y, w: 3.1, h: 0.62, fontFace: B, fontSize: 11.5, color: INK2, valign: "middle", margin: 0 });
    s.addText(b, { x: 11.5, y, w: 0.95, h: 0.62, fontFace: "Cambria", fontSize: 16, bold: true, color: col, align: "right", valign: "middle", margin: 0 });
    y += 0.72;
  });
  s.addText("A local observable is protected only while entanglement has not yet spread its light cone across the register.", {
    x: 8.2, y: 5.75, w: 4.4, h: 0.9, fontFace: B, fontSize: 12, italic: true, color: INK2, margin: 0,
  });
  s.addNotes("The textbook claim is that local observables avoid barren plateaus. At depth 4 a ring entangler already saturates the light cone for n <= 7, and locality stops mattering.");
}

// ===========================================================================
// 10 — The real trade-off
// ===========================================================================
{
  const s = darkSlide();
  kicker(s, "The takeaway", AMBER);
  title(s, "The quantum layer buys range, not freedom", { color: LIGHT });

  const two = [
    ["What you GET", "Ω_max grows exponentially in qubit count, from only O(nL) parameters. A genuinely compact way to reach high frequencies.", AQUA],
    ["What you DON'T", "It must steer up to O(L·2ⁿ) Fourier coefficients through a low-dimensional, unitarity-constrained image. The coefficients are not independently settable.", ORANGE],
  ];
  two.forEach(([head, body, col], i) => {
    const x = M + i * ((W - 2 * M) / 2 + 0.15);
    const w = (W - 2 * M) / 2 - 0.15;
    s.addShape(pres.ShapeType.roundRect, { x, y: 1.7, w, h: 2.5, rectRadius: 0.1, fill: { color: DARK2 } });
    s.addText(head, { x: x + 0.35, y: 1.95, w: w - 0.7, h: 0.5, fontFace: B, fontSize: 17, bold: true, color: col, margin: 0 });
    s.addText(body, { x: x + 0.35, y: 2.5, w: w - 0.7, h: 1.5, fontFace: B, fontSize: 14, color: PALE, margin: 0 });
  });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 4.5, w: W - 2 * M, h: 1.15, rectRadius: 0.1, fill: { color: LIGHT },
  });
  s.addText("A classical Fourier-feature layer spans the same Ω with fully independent coefficients — more parameters, strictly more representable functions.", {
    x: M + 0.35, y: 4.5, w: W - 2 * M - 0.7, h: 1.15, fontFace: B, fontSize: 15,
    bold: true, color: INK, valign: "middle", margin: 0,
  });
  s.addText("This single sentence explains every result we measured.", {
    x: M, y: 5.9, w: W - 2 * M, h: 0.5, fontFace: B, fontSize: 14.5, italic: true,
    color: AMBER, margin: 0,
  });
  s.addNotes("If you remember one slide, this is it.");
}

// ===========================================================================
// 11 — Design rules
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Methodology");
  title(s, "A design rule you can apply before training");

  const rules = [
    ["1", "Estimate the solution's bandwidth", "From the manufactured solution, a coarse classical solve, or the initial condition.", BLUE],
    ["2", "Choose Ω to cover it — and little more", "Ω_max ≳ k_max, but not far beyond: the ω^p weighting punishes excess support.", AQUA],
    ["3", "Pick the encoding, not the qubit count", "λⱼ = 2^(j−1) reaches Ω_max = L(2^n − 1); plain re-uploading only L·n.", AMBER],
    ["4", "Keep observables local AND entanglement shallow", "Locality alone does not protect gradients — the light cone does.", ORANGE],
    ["5", "Always run the Fourier-feature control", "If it ties the QAPINN, the benefit was the basis, not the quantum layer.", BLUE],
  ];
  let y = 1.7;
  rules.forEach(([n, head, body, col]) => {
    card(s, M, y, W - 2 * M, 0.98);
    disc(s, n, M + 0.3, y + 0.26, col);
    s.addText(head, { x: M + 1.0, y: y + 0.12, w: 5.1, h: 0.4, fontFace: B, fontSize: 14, bold: true, color: INK, margin: 0 });
    s.addText(body, { x: M + 1.0, y: y + 0.52, w: 10.6, h: 0.4, fontFace: B, fontSize: 12, color: INK2, margin: 0 });
    y += 1.08;
  });
  s.addNotes("This is the deliverable the challenge asked for: a methodology for building a problem-specific circuit.");
}

// ===========================================================================
// 12 — Limitations
// ===========================================================================
{
  const s = lightSlide();
  kicker(s, "Honest limits", ORANGE);
  title(s, "What this study cannot tell you");

  const lims = [
    ["Simulation only", "Noiseless statevector. Shot noise is likely the real obstacle: the residual takes SECOND derivatives of expectation values."],
    ["4 CPU cores, no GPU", "Capped at 4–6 qubits and 2–3 seeds. Small ablation differences fall inside seed noise and are labelled as such."],
    ["Partly circular design rule", "Choosing Ω needs the solution's spectrum. We use manufactured problems where it is known; adaptive support is future work."],
    ["An assumption that failed", "Our custom simulator was written expecting a large speed-up over PennyLane; it delivered ~1.5×. We report that rather than bury it."],
  ];
  let y = 1.75;
  lims.forEach(([head, body], i) => {
    const x = M + (i % 2) * ((W - 2 * M) / 2 + 0.15);
    if (i % 2 === 0 && i > 0) y += 2.15;
    const w = (W - 2 * M) / 2 - 0.15;
    card(s, x, y, w, 1.95);
    s.addShape(pres.ShapeType.ellipse, { x: x + 0.3, y: y + 0.28, w: 0.34, h: 0.34, fill: { color: ORANGE } });
    s.addText(head, { x: x + 0.78, y: y + 0.22, w: w - 1.1, h: 0.45, fontFace: B, fontSize: 14.5, bold: true, color: INK, valign: "middle", margin: 0 });
    s.addText(body, { x: x + 0.3, y: y + 0.78, w: w - 0.6, h: 1.05, fontFace: B, fontSize: 12.5, color: INK2, margin: 0 });
  });
  s.addNotes("Reporting the failed engineering assumption matters: it is the kind of thing that otherwise silently inflates a methods section.");
}

// ===========================================================================
// 13 — Future work
// ===========================================================================
{
  const s = darkSlide();
  kicker(s, "Where this goes", AQUA);
  title(s, "Attack the coefficient bottleneck", { color: LIGHT });

  const fw = [
    ["Multiple measurement bases", "Measure X, Y and Z — more read-out channels per state preparation, at no extra depth.", AQUA],
    ["Many small circuits, not one big one", "m parallel 4-qubit circuits give m× the coefficient freedom without paying 2^(−4m) in gradient variance.", BLUE],
    ["Non-periodic encodings", "The basis is periodic — good for wakes and vortex shedding, poor for boundary layers. Highest-value change for CFD.", AMBER],
    ["Adaptive support", "Grow Ω during training using the residual's high-mode content — a spectral analogue of adaptive mesh refinement.", AQUA],
  ];
  let y = 1.7;
  fw.forEach(([head, body, col], i) => {
    s.addShape(pres.ShapeType.roundRect, { x: M, y, w: W - 2 * M, h: 1.15, rectRadius: 0.08, fill: { color: DARK2 } });
    disc(s, i + 1, M + 0.32, y + 0.34, col);
    s.addText(head, { x: M + 1.02, y: y + 0.14, w: 5.0, h: 0.42, fontFace: B, fontSize: 14.5, bold: true, color: col, margin: 0 });
    s.addText(body, { x: M + 1.02, y: y + 0.58, w: 10.4, h: 0.45, fontFace: B, fontSize: 12.5, color: PALE, margin: 0 });
    y += 1.28;
  });
  s.addNotes("Near-term, the honest deployment is classical: the Fourier-feature PINN captures most of the benefit at a fraction of the cost.");
}

// ===========================================================================
// 14 — Close
// ===========================================================================
{
  const s = darkSlide();
  s.addText("What we would tell the field", {
    x: M, y: 1.5, w: W - 2 * M, h: 0.7, fontFace: H, fontSize: 34, bold: true, color: LIGHT, margin: 0,
  });

  const points = [
    ["A data re-uploading QAPINN is a truncated Fourier series.", AQUA],
    ["Report the Fourier-feature control, or the comparison is uninterpretable.", BLUE],
    ["Wide frequency support is not free — the PDE residual charges ω^p for it.", ORANGE],
    ["Locality does not protect gradients; the entanglement light cone does.", AMBER],
  ];
  let y = 2.5;
  points.forEach(([t, col]) => {
    s.addShape(pres.ShapeType.ellipse, { x: M, y: y + 0.13, w: 0.26, h: 0.26, fill: { color: col } });
    s.addText(t, {
      x: M + 0.6, y, w: W - 2 * M - 0.9, h: 0.55, fontFace: B, fontSize: 17,
      color: LIGHT, valign: "middle", margin: 0,
    });
    y += 0.78;
  });

  s.addShape(pres.ShapeType.roundRect, {
    x: M, y: 5.85, w: W - 2 * M, h: 0.9, rectRadius: 0.1, fill: { color: DARK2 },
  });
  s.addText("Full report, source, tests and reproducibility instructions:  github.com/Siriapps/WISER-BQP-26", {
    x: M + 0.3, y: 5.85, w: W - 2 * M - 0.6, h: 0.9, fontFace: B, fontSize: 14,
    color: PALE, valign: "middle", margin: 0,
  });
  s.addNotes("Thank you. Happy to go into the NTK analysis or the simulator verification in questions.");
}

const out = path.join(ROOT, "slides", "QAPINN_deck.pptx");
pres.writeFile({ fileName: out }).then(() => console.log("wrote " + out));
