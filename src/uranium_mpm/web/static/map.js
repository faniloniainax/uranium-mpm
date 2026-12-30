const labels = {
  consensus: "Consensus",
  knowledge: "Score fondé sur les connaissances",
  anomaly: "Score d’anomalie",
};

const descriptions = {
  consensus: "Combine le score fondé sur les connaissances et le score d’anomalie.",
  knowledge: "Combine les indicateurs géologiques disponibles selon les poids configurés.",
  anomaly: "Met en évidence les combinaisons d’indicateurs les plus inhabituelles.",
};

const apiUrl = (path) => path;

const map = L.map("map", {
  zoomControl: true,
  minZoom: 4,
  maxZoom: 13,
  wheelPxPerZoomLevel: 90,
  tap: true,
  touchZoom: true,
});

L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
  maxZoom: 19,
  attribution: '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>',
}).addTo(map);

const layerSelect = document.querySelector("#layer-select");
const opacityRange = document.querySelector("#opacity-range");
const opacityValue = document.querySelector("#opacity-value");
const description = document.querySelector("#layer-description");
const layerName = document.querySelector("#map-layer-name");
const pointTitle = document.querySelector("#point-title");
const pointCoordinates = document.querySelector("#point-coordinates");
const statusMessage = document.querySelector("#status-message");
let predictionOverlay = null;
let latestQuery = 0;

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

async function showPredictionLayer(layer) {
  layerName.textContent = labels[layer];
  description.textContent = descriptions[layer];
  document.querySelectorAll(".score-row[data-score]").forEach((row) => {
    row.classList.toggle("selected", row.dataset.score === layer);
  });

  try {
    const response = await fetch(apiUrl(`/heatmap/${layer}/meta`));
    if (!response.ok) throw new Error("Carte indisponible. Lancez d’abord le pipeline.");
    const metadata = await response.json();
    if (predictionOverlay) map.removeLayer(predictionOverlay);
    predictionOverlay = L.imageOverlay(apiUrl(`/heatmap/${layer}.png`), metadata.bounds, {
      opacity: Number(opacityRange.value) / 100,
      interactive: false,
      crossOrigin: true,
    }).addTo(map);

    if (!map.hasLayer(predictionOverlay) || !map._uraniumBoundsSet) {
      map.fitBounds(metadata.bounds, { padding: [22, 22] });
      map._uraniumBoundsSet = true;
    }
    setStatus("Couche chargée. Cliquez sur la carte pour consulter les scores.");
  } catch (error) {
    setStatus(error.message || "Impossible de charger cette couche.", true);
  }
}

function formatScore(value) {
  return value === null || value === undefined ? "Sans donnée" : Number(value).toFixed(3);
}

function showQuery(data) {
  pointTitle.textContent = "Point sélectionné";
  pointCoordinates.textContent = `${data.coordinates.lat.toFixed(4)}°, ${data.coordinates.lon.toFixed(4)}°`;
  for (const key of ["consensus", "knowledge", "anomaly"]) {
    const row = document.querySelector(`[data-score="${key}"] strong`);
    row.textContent = formatScore(data.scores[key]);
  }
  const coverage = document.querySelector("#coverage-row strong");
  coverage.textContent = data.data_coverage === null ? "Sans donnée" : `${(data.data_coverage * 100).toFixed(1)} %`;

  const selectedScore = data.scores[layerSelect.value];
  const popupScore = selectedScore === null ? "Aucun score disponible à cet emplacement." : `Score ${labels[layerSelect.value].toLowerCase()} : ${formatScore(selectedScore)}`;
  L.popup({ closeButton: true, autoPanPadding: [30, 30] })
    .setLatLng([data.coordinates.lat, data.coordinates.lon])
    .setContent(`<div class="popup-title">Point consulté</div><div class="popup-score">${popupScore}</div>`)
    .openOn(map);
  setStatus("Scores extraits du pixel le plus proche.");
}

map.on("click", async (event) => {
  const requestId = ++latestQuery;
  const { lat, lng } = event.latlng;
  pointTitle.textContent = "Chargement…";
  pointCoordinates.textContent = `${lat.toFixed(4)}°, ${lng.toFixed(4)}°`;
  setStatus("Lecture des scores à cet emplacement…");
  try {
    const response = await fetch(apiUrl(`/query?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lng)}`));
    if (!response.ok) throw new Error("La requête de scores a échoué.");
    const data = await response.json();
    if (requestId === latestQuery) showQuery(data);
  } catch (error) {
    if (requestId === latestQuery) {
      pointTitle.textContent = "Lecture impossible";
      setStatus(error.message, true);
    }
  }
});

layerSelect.addEventListener("change", () => showPredictionLayer(layerSelect.value));
opacityRange.addEventListener("input", () => {
  const opacity = Number(opacityRange.value) / 100;
  opacityValue.value = `${opacityRange.value} %`;
  opacityValue.textContent = `${opacityRange.value} %`;
  if (predictionOverlay) predictionOverlay.setOpacity(opacity);
});

showPredictionLayer(layerSelect.value);
