const labels = {
  consensus: "Consensus",
  knowledge: "Score fondé sur les connaissances",
  anomaly: "Score d'anomalie",
};

const descriptions = {
  consensus: "Combine le score fondé sur les connaissances et le score d'anomalie.",
  knowledge: "Combine les indicateurs géologiques disponibles selon les poids configurés.",
  anomaly: "Met en évidence les combinaisons d'indicateurs les plus inhabituelles.",
};

const staticSite = document.documentElement.dataset.staticSite === "true";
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
let staticLayerIndex = null;
const staticSamples = {};
let latestQuery = 0;

function setStatus(message, isError = false) {
  statusMessage.textContent = message;
  statusMessage.classList.toggle("error", isError);
}

async function loadStaticIndex() {
  if (staticLayerIndex) return staticLayerIndex;
  const response = await fetch("./site-data/layers.json");
  if (!response.ok) throw new Error("Les cartes statiques sont indisponibles.");
  staticLayerIndex = await response.json();
  return staticLayerIndex;
}

async function loadStaticSamples() {
  if (Object.keys(staticSamples).length) return staticSamples;
  const index = await loadStaticIndex();
  const entries = await Promise.all(Object.entries(index.layers).map(async ([name, layer]) => {
    const response = await fetch(`./${layer.values}`);
    if (!response.ok) throw new Error("Les scores statiques sont indisponibles.");
    const buffer = await response.arrayBuffer();
    if (buffer.byteLength !== layer.width * layer.height * 4) {
      throw new Error("La taille d'une couche de scores est incorrecte.");
    }
    return [name, { ...layer, values: new Float32Array(buffer) }];
  }));
  for (const [name, layer] of entries) staticSamples[name] = layer;
  return staticSamples;
}

async function showPredictionLayer(layer) {
  layerName.textContent = labels[layer];
  description.textContent = descriptions[layer];
  document.querySelectorAll(".score-row[data-score]").forEach((row) => {
    row.classList.toggle("selected", row.dataset.score === layer);
  });

  try {
    let bounds;
    let imageUrl;
    if (staticSite) {
      const index = await loadStaticIndex();
      bounds = index.layers[layer].bounds;
      imageUrl = `./${index.layers[layer].image}`;
    } else {
      const response = await fetch(`/heatmap/${layer}/meta`);
      if (!response.ok) throw new Error("Carte indisponible. Lancez d'abord le pipeline.");
      const metadata = await response.json();
      bounds = metadata.bounds;
      imageUrl = `/heatmap/${layer}.png`;
    }

    if (predictionOverlay) map.removeLayer(predictionOverlay);
    predictionOverlay = L.imageOverlay(imageUrl, bounds, {
      opacity: Number(opacityRange.value) / 100,
      interactive: false,
      crossOrigin: true,
    }).addTo(map);

    if (!map._uraniumBoundsSet) {
      map.fitBounds(bounds, { padding: [22, 22] });
      map._uraniumBoundsSet = true;
    }
    setStatus(staticSite
      ? "Couche chargée. Cliquez sur la carte pour lire les scores dans votre navigateur."
      : "Couche chargée. Cliquez sur la carte pour consulter les scores.");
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
    document.querySelector(`[data-score="${key}"] strong`).textContent = formatScore(data.scores[key]);
  }
  document.querySelector("#coverage-row strong").textContent = data.data_coverage === null
    ? "Sans donnée"
    : `${(data.data_coverage * 100).toFixed(1)} %`;

  const selectedScore = data.scores[layerSelect.value];
  const popupScore = selectedScore === null
    ? "Aucun score disponible à cet emplacement."
    : `Score ${labels[layerSelect.value].toLowerCase()} : ${formatScore(selectedScore)}`;
  L.popup({ closeButton: true, autoPanPadding: [30, 30] })
    .setLatLng([data.coordinates.lat, data.coordinates.lon])
    .setContent(`<div class="popup-title">Point consulté</div><div class="popup-score">${popupScore}</div>`)
    .openOn(map);
  setStatus(staticSite
    ? "Scores lus dans les cartes statiques du navigateur."
    : "Scores extraits du pixel le plus proche.");
}

function sampleStaticLayer(layer, lat, lon) {
  const [[south, west], [north, east]] = layer.bounds;
  if (lat < south || lat > north || lon < west || lon > east) return null;
  const row = Math.min(layer.height - 1, Math.floor((north - lat) / (north - south) * layer.height));
  const col = Math.min(layer.width - 1, Math.floor((lon - west) / (east - west) * layer.width));
  const value = layer.values[row * layer.width + col];
  return Number.isFinite(value) ? value : null;
}

map.on("click", async (event) => {
  const requestId = ++latestQuery;
  const { lat, lng: lon } = event.latlng;
  pointTitle.textContent = staticSite ? "Lecture des scores" : "Chargement...";
  pointCoordinates.textContent = `${lat.toFixed(4)}°, ${lon.toFixed(4)}°`;
  setStatus(staticSite ? "Lecture des scores dans le navigateur..." : "Lecture des scores à cet emplacement...");
  try {
    let data;
    if (staticSite) {
      const layers = await loadStaticSamples();
      data = {
        coordinates: { lat, lon },
        scores: {
          consensus: sampleStaticLayer(layers.consensus, lat, lon),
          knowledge: sampleStaticLayer(layers.knowledge, lat, lon),
          anomaly: sampleStaticLayer(layers.anomaly, lat, lon),
        },
        data_coverage: sampleStaticLayer(layers.coverage, lat, lon),
      };
    } else {
      const response = await fetch(`/query?lat=${encodeURIComponent(lat)}&lon=${encodeURIComponent(lon)}`);
      if (!response.ok) throw new Error("La requête de scores a échoué.");
      data = await response.json();
    }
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
  opacityValue.value = `${opacityRange.value} %`;
  opacityValue.textContent = `${opacityRange.value} %`;
  if (predictionOverlay) predictionOverlay.setOpacity(Number(opacityRange.value) / 100);
});

showPredictionLayer(layerSelect.value);
