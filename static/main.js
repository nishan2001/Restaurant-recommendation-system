let ratingChart = null;
let sentimentChart = null;

// Fetch restaurant names for autocomplete
async function fetchRestaurants() {
  const res = await fetch("/api/restaurants");
  const names = await res.json();
  const dl = document.querySelector("#restaurants");
  dl.innerHTML = "";
  names.forEach(n => {
    const opt = document.createElement("option");
    opt.value = n;
    dl.appendChild(opt);
  });
}

// Ensure chart is fully reset and created
function ensureChart(ctx, type, data, options = {}) {
  ctx.clearRect(0, 0, ctx.canvas.width, ctx.canvas.height);
  if (ctx.id === "ratingChart" && ratingChart) { ratingChart.destroy(); ratingChart = null; }
  if (ctx.id === "sentimentChart" && sentimentChart) { sentimentChart.destroy(); sentimentChart = null; }

  const chart = new Chart(ctx, { type, data, options });
  if (ctx.id === "ratingChart") ratingChart = chart;
  if (ctx.id === "sentimentChart") sentimentChart = chart;
}

// Search and display data
async function search() {
  const input = document.querySelector("#restaurant");
  const status = document.querySelector("#status");
  const name = input.value.trim();
  if (!name) return;

  document.querySelector("#examplesPos").innerHTML = "";
  document.querySelector("#examplesNeg").innerHTML = "";
  status.textContent = "Loading…";

  try {
    const res = await fetch(`/api/summary?restaurant=${encodeURIComponent(name)}`);
    if (!res.ok) throw new Error("Not found");
    const data = await res.json();

    // KPIs
    document.querySelector("#displayName").textContent = data.restaurant;
    document.querySelector("#totalReviews").textContent = data.total_reviews;
    document.querySelector("#avgRating").textContent = data.average_rating;
    document.querySelector("#posCount").textContent = data.positive;
    document.querySelector("#negCount").textContent = data.negative;

    // Rating chart
    const labels = ["1","2","3","4","5"];
    const values = labels.map(k => data.rating_counts[k] || 0);
    ensureChart(
      document.getElementById("ratingChart").getContext("2d"),
      "bar",
      { labels, datasets: [{ label:"Count", data: values, backgroundColor:"rgba(54,162,235,0.6)", borderColor:"rgba(54,162,235,1)", borderWidth:1 }] },
      { responsive:true, plugins:{ legend:{ display:false } }, scales:{ y:{ beginAtZero:true, precision:0 } } }
    );

    // Sentiment chart
    ensureChart(
      document.getElementById("sentimentChart").getContext("2d"),
      "doughnut",
      { labels:["Positive","Negative"], datasets:[{ data:[data.positive,data.negative], backgroundColor:["rgba(75,192,192,0.7)","rgba(255,99,132,0.7)"], borderColor:["rgba(75,192,192,1)","rgba(255,99,132,1)"], borderWidth:1 }] },
      { responsive:true, plugins:{ legend:{ position:"bottom" } } }
    );

    // Example reviews
    const posUl = document.querySelector("#examplesPos");
    const negUl = document.querySelector("#examplesNeg");
    (data.examples.positive || []).forEach(t => { const li=document.createElement("li"); li.textContent=t; posUl.appendChild(li); });
    (data.examples.negative || []).forEach(t => { const li=document.createElement("li"); li.textContent=t; negUl.appendChild(li); });

    status.textContent = "Done";
  } catch(e) {
    status.textContent = "Not found";
    document.querySelector("#displayName").textContent = "—";
    document.querySelector("#totalReviews").textContent = "0";
    document.querySelector("#avgRating").textContent = "0.0";
    document.querySelector("#posCount").textContent = "0";
    document.querySelector("#negCount").textContent = "0";
    document.querySelector("#examplesPos").innerHTML = "";
    document.querySelector("#examplesNeg").innerHTML = "";
    if (ratingChart){ ratingChart.destroy(); ratingChart=null; }
    if (sentimentChart){ sentimentChart.destroy(); sentimentChart=null; }
  }
}

// Predict review sentiment
async function predictReview() {
  const reviewText = document.querySelector("#newReview").value.trim();
  const resultEl = document.querySelector("#predictedSentiment");
  if (!reviewText) { resultEl.textContent = "Please enter a review!"; return; }

  resultEl.textContent = "Analyzing...";
  try {
    const res = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ review: reviewText })
    });
    const data = await res.json();
    resultEl.textContent = data.sentiment;
  } catch(e) {
    resultEl.textContent = "Error predicting sentiment";
  }
}

// Initialize
document.addEventListener("DOMContentLoaded", async () => {
  await fetchRestaurants();
  document.querySelector("#searchBtn").addEventListener("click", search);
  document.querySelector("#restaurant").addEventListener("keydown", (e)=>{ if(e.key==="Enter") search(); });
  document.querySelector("#predictBtn").addEventListener("click", predictReview);
});
