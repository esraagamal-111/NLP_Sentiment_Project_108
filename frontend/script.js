
async function predictSentiment() {
  const review = document.getElementById("review").value.trim();
  const result = document.getElementById("result");
  const error = document.getElementById("error");
  const loading = document.getElementById("loading");
  const button = document.getElementById("predictBtn");

  result.classList.add("hidden");
  error.textContent = "";

  if (!review) {
    error.textContent = "Please enter a review.";
    return;
  }

  loading.textContent = "Analyzing...";
  button.disabled = true;

  try {
    const response = await fetch("/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ text: review })
    });

    const rawResponse = await response.text();

    console.log("HTTP Status:", response.status);
    console.log("API Response:", rawResponse);

    let data;

    try {
      data = JSON.parse(rawResponse);
    } catch {
      throw new Error(
        `API returned an invalid response. HTTP ${response.status}: ${rawResponse}`
      );
    }

    if (!response.ok) {
      throw new Error(data.detail || "Prediction failed.");
    }

    const prediction = document.getElementById("prediction");
    prediction.textContent = data.prediction;
    prediction.className =
      data.prediction === "Positive" ? "positive" : "negative";

    document.getElementById("confidence").textContent =
      (data.confidence * 100).toFixed(2) + "%";

    result.classList.remove("hidden");

  } catch (err) {
    error.textContent = err.message;
    console.error(err);

  } finally {
    loading.textContent = "";
    button.disabled = false;
  }
}
