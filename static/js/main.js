const form = document.querySelector("#fraudForm");
const btn = document.querySelector("#submitBtn");

const loading = document.querySelector("#loadingBox");
const result = document.querySelector("#resultBox");
const error = document.querySelector("#errorBox");

const label = document.querySelector("#resultLabel");
const percent = document.querySelector("#resultPercent");
const message = document.querySelector("#resultMessage");
const bar = document.querySelector("#progressFill");

form.addEventListener("submit", async (e) => {
  e.preventDefault();

  loading.classList.remove("hidden");
  result.classList.add("hidden");
  error.classList.add("hidden");

  btn.disabled = true;
  btn.innerText = "Analyzing...";

  const formData = new FormData(form);
  const payload = {};

  formData.forEach((v, k) => (payload[k] = isNaN(v) ? v : Number(v)));

  try {
    const res = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await res.json();

    loading.classList.add("hidden");
    btn.disabled = false;
    btn.innerText = "Run Analysis";

    const score = Number(data.fraud_probability || 0);

    percent.innerText = score + "%";
    bar.style.width = score + "%";

    if (data.label.toLowerCase().includes("fraud")) {
      label.innerText = "Fraud Risk";
      bar.style.background = "linear-gradient(90deg,#ef4444,#fb923c)";
      message.innerText = "High fraud probability detected.";
    } else {
      label.innerText = "Low Risk";
      bar.style.background = "linear-gradient(90deg,#22c55e,#4ade80)";
      message.innerText = "Claim appears normal.";
    }

    result.classList.remove("hidden");
  } catch (err) {
    loading.classList.add("hidden");
    btn.disabled = false;
    btn.innerText = "Run Analysis";

    error.innerText = "Server error";
    error.classList.remove("hidden");
  }
});
