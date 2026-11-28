export interface CompactTree {
  readonly f: readonly number[];
  readonly t: readonly number[];
  readonly l: readonly number[];
  readonly r: readonly number[];
}

export interface AirlineStats {
  readonly count: number;
  readonly avgPrice: number;
}

export interface ObservedRoute {
  readonly source: string;
  readonly destination: string;
  readonly count: number;
}

export interface ModelMetrics {
  readonly r2: number;
  readonly mae: number;
  readonly rmse: number;
  readonly mape: number;
  readonly trainSamples: number;
  readonly testSamples: number;
}

export interface FlightModelArtifact {
  readonly version: number;
  readonly modelType: string;
  readonly metrics: ModelMetrics;
  readonly airlines: readonly string[];
  readonly airlineStats: Readonly<Record<string, AirlineStats>>;
  readonly sources: readonly string[];
  readonly destinations: readonly string[];
  readonly stops: readonly string[];
  readonly destinationAliases: Readonly<Record<string, string>>;
  readonly encodings: {
    readonly airlines: Readonly<Record<string, number>>;
    readonly destinations: Readonly<Record<string, number>>;
    readonly stops: Readonly<Record<string, number>>;
    readonly sourceOrder: readonly string[];
  };
  readonly featureColumns: readonly string[];
  readonly observedRoutes: readonly ObservedRoute[];
  readonly routesBySource: Readonly<Record<string, readonly string[]>>;
  readonly datasetRows: number;
  readonly currency: string;
  readonly trees: readonly CompactTree[];
}

export interface FlightQuery {
  readonly airline: string;
  readonly source: string;
  readonly destination: string;
  readonly totalStops: string;
  readonly journeyDay: number;
  readonly journeyMonth: number;
  readonly depHour: number;
  readonly depMinute: number;
  readonly arrivalHour: number;
  readonly arrivalMinute: number;
  readonly durationHours: number;
  readonly durationMins: number;
}

export interface PredictionResult {
  readonly priceInr: number;
  readonly formattedPrice: string;
  readonly normalizedDestination: string;
  readonly observedRouteCount: number;
  readonly featureVector: readonly number[];
}

/**
 * Compute flight duration in hours and minutes between departure and arrival times,
 * automatically wrapping across midnight if arrival time is earlier than departure time.
 */
export function computeDurationFromTimes(
  depHour: number,
  depMinute: number,
  arrivalHour: number,
  arrivalMinute: number
): { hours: number; mins: number } {
  const depTotal = depHour * 60 + depMinute;
  let arrTotal = arrivalHour * 60 + arrivalMinute;
  if (arrTotal <= depTotal) {
    arrTotal += 24 * 60;
  }
  const diff = arrTotal - depTotal;
  return {
    hours: Math.floor(diff / 60),
    mins: diff % 60,
  };
}

/** Normalize destination alias (e.g. "New Delhi" -> "Delhi") per the ML training pipeline. */
export function normalizeDestination(
  destination: string,
  aliases: Readonly<Record<string, string>>
): string {
  return aliases[destination] ?? destination;
}

/** Return the raw Destination values observed for a given Source city. */
export function getValidDestinationsForSource(
  source: string,
  artifact: FlightModelArtifact
): readonly string[] {
  return artifact.routesBySource[source] ?? [];
}

/** Check how many flights in the training dataset share the given Source -> Destination pair. */
export function findObservedRouteCount(
  source: string,
  destination: string,
  artifact: FlightModelArtifact
): number {
  const normalizedDest = normalizeDestination(destination, artifact.destinationAliases);
  const match = artifact.observedRoutes.find(
    (route) => route.source === source && route.destination === normalizedDest
  );
  return match?.count ?? 0;
}

/** Validate user flight inputs against the loaded model schema. Returns an error message or null. */
export function validateFlightQuery(
  query: FlightQuery,
  artifact: FlightModelArtifact
): string | null {
  if (!query.airline || !(query.airline in artifact.encodings.airlines)) {
    return 'Veuillez sélectionner une compagnie aérienne valide.';
  }
  if (!query.source || !artifact.encodings.sourceOrder.includes(query.source)) {
    return 'Veuillez sélectionner une ville de départ valide.';
  }
  const normalizedDest = normalizeDestination(query.destination, artifact.destinationAliases);
  if (!query.destination || !(normalizedDest in artifact.encodings.destinations)) {
    return "Veuillez sélectionner une ville d'arrivée valide.";
  }
  if (query.source === normalizedDest) {
    return "La ville de départ et la ville d'arrivée doivent être différentes.";
  }
  const allowedDestinations = getValidDestinationsForSource(query.source, artifact);
  if (allowedDestinations.length > 0 && !allowedDestinations.includes(query.destination)) {
    return `Aucun vol direct ou enregistré entre ${query.source} et ${query.destination}.`;
  }
  if (!query.totalStops || !(query.totalStops in artifact.encodings.stops)) {
    return "Veuillez indiquer le nombre d'escales.";
  }
  if (query.journeyMonth < 1 || query.journeyMonth > 12 || query.journeyDay < 1 || query.journeyDay > 31) {
    return 'Veuillez saisir une date de voyage valide.';
  }
  if (query.durationHours < 0 || query.durationMins < 0 || query.durationMins > 59) {
    return 'La durée du vol est invalide.';
  }
  if (query.durationHours === 0 && query.durationMins === 0) {
    return 'La durée du vol doit être supérieure à 0 minute.';
  }
  return null;
}

/**
 * Encode a validated FlightQuery into the exact feature vector expected by the RandomForest trees.
 */
export function encodeFlightFeatures(
  query: FlightQuery,
  artifact: FlightModelArtifact
): number[] {
  const normalizedDest = normalizeDestination(query.destination, artifact.destinationAliases);
  const airlineCode = artifact.encodings.airlines[query.airline];
  const destCode = artifact.encodings.destinations[normalizedDest];
  const stopsCode = artifact.encodings.stops[query.totalStops];

  if (airlineCode === undefined || destCode === undefined || stopsCode === undefined) {
    throw new Error('Impossible d’encoder les variables catégorielles du vol.');
  }

  const baseFeatures: Record<string, number> = {
    Airline: airlineCode,
    Destination: destCode,
    Total_Stops: stopsCode,
    Journey_day: query.journeyDay,
    Journey_month: query.journeyMonth,
    Dep_Time_hour: query.depHour,
    Dep_Time_minute: query.depMinute,
    Arrival_Time_hour: query.arrivalHour,
    Arrival_Time_minute: query.arrivalMinute,
    Duration_hours: query.durationHours,
    Duration_mins: query.durationMins,
  };

  for (const src of artifact.encodings.sourceOrder) {
    baseFeatures[`Source_${src}`] = query.source === src ? 1 : 0;
  }

  return artifact.featureColumns.map((col) => {
    const val = baseFeatures[col];
    if (val === undefined) {
      throw new Error(`Feature manquante lors de l'encodage : ${col}`);
    }
    return val;
  });
}

/** Format an INR price cleanly in French locale (e.g. "10 425 ₹"). */
export function formatInrPrice(amount: number): string {
  const rounded = Math.round(amount);
  return `${new Intl.NumberFormat('fr-FR').format(rounded)} ₹`;
}
