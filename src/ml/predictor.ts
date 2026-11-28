import {
  type CompactTree,
  type FlightModelArtifact,
  type FlightQuery,
  type PredictionResult,
  encodeFlightFeatures,
  findObservedRouteCount,
  formatInrPrice,
  normalizeDestination,
  validateFlightQuery,
} from '../domain/flight.ts';

const LEAF_FEATURE_INDEX = -2;

/** Evaluate a single scikit-learn exported decision tree on an encoded feature vector. */
export function evaluateTree(tree: CompactTree, features: readonly number[]): number {
  let nodeIdx = 0;
  while (true) {
    const featIdx = tree.f[nodeIdx];
    if (featIdx === LEAF_FEATURE_INDEX) {
      return tree.t[nodeIdx];
    }
    const value = features[featIdx];
    const threshold = tree.t[nodeIdx];
    nodeIdx = value <= threshold ? tree.l[nodeIdx] : tree.r[nodeIdx];
  }
}

/** Average predictions across all trees in the exported RandomForestRegressor. */
export function predictFromForest(
  trees: readonly CompactTree[],
  features: readonly number[]
): number {
  if (trees.length === 0) {
    throw new Error('Le modèle ne contient aucun arbre de décision.');
  }
  let sum = 0;
  for (let i = 0; i < trees.length; i++) {
    sum += evaluateTree(trees[i], features);
  }
  return sum / trees.length;
}

/** Validate, encode, and predict ticket price for a FlightQuery. */
export function predictFlightPrice(
  query: FlightQuery,
  artifact: FlightModelArtifact
): PredictionResult {
  const validationError = validateFlightQuery(query, artifact);
  if (validationError !== null) {
    throw new Error(validationError);
  }

  const featureVector = encodeFlightFeatures(query, artifact);
  const rawPrice = predictFromForest(artifact.trees, featureVector);
  const priceInr = Math.round(rawPrice * 100) / 100;
  const normalizedDestination = normalizeDestination(
    query.destination,
    artifact.destinationAliases
  );
  const observedRouteCount = findObservedRouteCount(query.source, query.destination, artifact);

  return {
    priceInr,
    formattedPrice: formatInrPrice(priceInr),
    normalizedDestination,
    observedRouteCount,
    featureVector,
  };
}

/** Fetch the static exported RandomForest JSON artifact relative to the current page base URI. */
export async function loadFlightModel(
  relativePath = 'model/flight_model.json'
): Promise<FlightModelArtifact> {
  const modelUrl = new URL(relativePath, document.baseURI).toString();
  const response = await fetch(modelUrl);
  if (!response.ok) {
    throw new Error(
      `Impossible de charger le modèle ML (HTTP ${response.status}).`
    );
  }
  return (await response.json()) as FlightModelArtifact;
}
