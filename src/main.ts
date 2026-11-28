import './style.css';
import {
  type FlightModelArtifact,
  type FlightQuery,
  computeDurationFromTimes,
  findObservedRouteCount,
  formatInrPrice,
  getValidDestinationsForSource,
  normalizeDestination,
} from './domain/flight.ts';
import { loadFlightModel, predictFlightPrice } from './ml/predictor.ts';
import { initAccessibleValidation } from './ui/formValidation.ts';

function parseTimeInput(value: string): { hour: number; minute: number } | null {
  const match = /^(\d{2}):(\d{2})$/.exec(value);
  if (!match) return null;
  return {
    hour: Number.parseInt(match[1], 10),
    minute: Number.parseInt(match[2], 10),
  };
}

function parseDateInput(value: string): { day: number; month: number } | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(value);
  if (!match) return null;
  return {
    month: Number.parseInt(match[2], 10),
    day: Number.parseInt(match[3], 10),
  };
}

function populateSelectOptions(selectEl: HTMLSelectElement, values: readonly string[]): void {
  selectEl.querySelectorAll('option:not([disabled])').forEach((opt) => opt.remove());
  for (const val of values) {
    const option = document.createElement('option');
    option.value = val;
    option.textContent = val;
    selectEl.append(option);
  }
}

function renderStopsRadios(container: HTMLElement, stops: readonly string[]): void {
  container.replaceChildren();
  stops.forEach((stopLabel, index) => {
    const wrapper = document.createElement('div');
    wrapper.className = 'stop-option';

    const input = document.createElement('input');
    input.type = 'radio';
    input.name = 'totalStops';
    input.id = `stop-${index}`;
    input.value = stopLabel;
    input.required = true;
    if (index === 0) {
      input.checked = true;
    }

    const label = document.createElement('label');
    label.htmlFor = input.id;
    label.textContent = stopLabel;

    wrapper.append(input, label);
    container.append(wrapper);
  });
}

function renderMetrics(artifact: FlightModelArtifact): void {
  const r2El = document.getElementById('metric-r2');
  const maeEl = document.getElementById('metric-mae');
  const rmseEl = document.getElementById('metric-rmse');
  const samplesEl = document.getElementById('metric-samples');

  if (r2El) r2El.textContent = artifact.metrics.r2.toFixed(4);
  if (maeEl) maeEl.textContent = formatInrPrice(artifact.metrics.mae);
  if (rmseEl) rmseEl.textContent = formatInrPrice(artifact.metrics.rmse);
  if (samplesEl) {
    samplesEl.textContent = new Intl.NumberFormat('fr-FR').format(artifact.datasetRows);
  }
}

function renderPredictionResult(
  container: HTMLElement,
  query: FlightQuery,
  formattedPrice: string,
  normalizedDest: string,
  observedRouteCount: number
): void {
  const wrapper = document.createElement('div');

  const kicker = document.createElement('p');
  kicker.className = 'price-kicker';
  kicker.textContent = 'Prix estimé du billet';

  const price = document.createElement('p');
  price.className = 'price-tag';
  price.textContent = formattedPrice;

  const list = document.createElement('ul');
  list.className = 'summary-list';

  const items: Array<[string, string]> = [
    ['Compagnie', query.airline],
    [
      'Itinéraire',
      query.destination === normalizedDest
        ? `${query.source} → ${query.destination}`
        : `${query.source} → ${query.destination} (${normalizedDest})`,
    ],
    ['Escales', query.totalStops],
    ['Date', `${String(query.journeyDay).padStart(2, '0')}/${String(query.journeyMonth).padStart(2, '0')}`],
    [
      'Horaires',
      `${String(query.depHour).padStart(2, '0')}:${String(query.depMinute).padStart(2, '0')} → ${String(query.arrivalHour).padStart(2, '0')}:${String(query.arrivalMinute).padStart(2, '0')}`,
    ],
    ['Durée', `${query.durationHours}h ${query.durationMins}m`],
    [
      'Historique du trajet',
      observedRouteCount > 0 ? `${observedRouteCount} vols observés` : 'Trajet combiné hors base directe',
    ],
  ];

  for (const [labelText, valueText] of items) {
    const li = document.createElement('li');
    const span = document.createElement('span');
    span.textContent = labelText;
    const strong = document.createElement('strong');
    strong.textContent = valueText;
    li.append(span, strong);
    list.append(li);
  }

  wrapper.append(kicker, price, list);
  container.replaceChildren(wrapper);
}

async function bootstrap(): Promise<void> {
  const form = document.getElementById('flight-form') as HTMLFormElement | null;
  const airlineSelect = document.getElementById('airline') as HTMLSelectElement | null;
  const sourceSelect = document.getElementById('source') as HTMLSelectElement | null;
  const destSelect = document.getElementById('destination') as HTMLSelectElement | null;
  const stopsGroup = document.getElementById('stops-group');
  const journeyDateInput = document.getElementById('journey-date') as HTMLInputElement | null;
  const depTimeInput = document.getElementById('dep-time') as HTMLInputElement | null;
  const arrTimeInput = document.getElementById('arrival-time') as HTMLInputElement | null;
  const durHoursInput = document.getElementById('duration-hours') as HTMLInputElement | null;
  const durMinsInput = document.getElementById('duration-mins') as HTMLInputElement | null;
  const airlineHint = document.getElementById('airline-hint');
  const routeHint = document.getElementById('route-hint');
  const statusPill = document.getElementById('model-status');
  const predictionOutput = document.getElementById('prediction-output');

  if (
    !form ||
    !airlineSelect ||
    !sourceSelect ||
    !destSelect ||
    !stopsGroup ||
    !journeyDateInput ||
    !depTimeInput ||
    !arrTimeInput ||
    !durHoursInput ||
    !durMinsInput ||
    !predictionOutput
  ) {
    return;
  }

  const { syncControl } = initAccessibleValidation(form);

  let artifact: FlightModelArtifact;
  try {
    artifact = await loadFlightModel();
  } catch (err) {
    if (statusPill) {
      statusPill.textContent = 'Erreur de chargement du modèle';
    }
    predictionOutput.textContent =
      err instanceof Error ? err.message : 'Erreur inconnue lors du chargement.';
    return;
  }

  populateSelectOptions(airlineSelect, artifact.airlines);
  populateSelectOptions(sourceSelect, artifact.sources);
  renderStopsRadios(stopsGroup, artifact.stops);
  renderMetrics(artifact);

  if (statusPill) {
    statusPill.textContent = 'Modèle prêt';
    statusPill.classList.add('ready');
  }

  const updateAirlineInfo = (): void => {
    if (!airlineHint) return;
    const selected = airlineSelect.value;
    if (!selected) {
      airlineHint.textContent =
        `Liste exacte des ${artifact.airlines.length} compagnies de la colonne Airline du dataset.`;
      return;
    }
    const stats = artifact.airlineStats[selected];
    if (stats) {
      airlineHint.textContent =
        `${selected} — ${new Intl.NumberFormat('fr-FR').format(stats.count)} vols observés, tarif moyen ${formatInrPrice(stats.avgPrice)}.`;
    }
  };

  const validateRoute = (): void => {
    const src = sourceSelect.value;
    const dst = destSelect.value;
    const normalizedDest = dst ? normalizeDestination(dst, artifact.destinationAliases) : '';

    if (src && dst && src === normalizedDest) {
      destSelect.setCustomValidity("La ville d'arrivée doit être différente de la ville de départ.");
    } else {
      destSelect.setCustomValidity('');
    }
    syncControl(destSelect);

    if (!routeHint) return;
    if (!src || !dst) {
      routeHint.hidden = true;
      return;
    }

    if (src === normalizedDest) {
      routeHint.hidden = false;
      routeHint.className = 'route-banner unseen';
      routeHint.textContent = "Attention : la ville de départ et d'arrivée sont identiques.";
      return;
    }

    const count = findObservedRouteCount(src, dst, artifact);
    routeHint.hidden = false;
    if (count > 0) {
      routeHint.className = 'route-banner';
      routeHint.textContent = `Liaison directe présente dans le dataset (${new Intl.NumberFormat('fr-FR').format(count)} vols enregistrés).`;
    } else {
      routeHint.className = 'route-banner unseen';
      routeHint.textContent = `Combinaison ${src} → ${normalizedDest} non présente telle quelle dans Data_Train.xlsx : l'estimation reste indicative.`;
    }
  };

  const updateDestinationOptions = (): void => {
    const src = sourceSelect.value;
    const placeholder = destSelect.querySelector<HTMLOptionElement>('option[disabled]');
    const previousDest = destSelect.value;

    if (!src) {
      populateSelectOptions(destSelect, []);
      destSelect.disabled = true;
      destSelect.value = '';
      if (placeholder) placeholder.textContent = "Choisissez d'abord le départ…";
      validateRoute();
      return;
    }

    const validDestinations = getValidDestinationsForSource(src, artifact);
    destSelect.disabled = false;
    if (placeholder) placeholder.textContent = "Choisir l'arrivée…";
    populateSelectOptions(destSelect, validDestinations);

    if (validDestinations.length === 1) {
      destSelect.value = validDestinations[0];
    } else if (validDestinations.includes(previousDest)) {
      destSelect.value = previousDest;
    } else {
      destSelect.value = '';
    }

    validateRoute();
  };

  const syncDurationFromTimes = (): void => {
    const dep = parseTimeInput(depTimeInput.value);
    const arr = parseTimeInput(arrTimeInput.value);
    if (!dep || !arr) return;
    const { hours, mins } = computeDurationFromTimes(dep.hour, dep.minute, arr.hour, arr.minute);
    durHoursInput.value = String(hours);
    durMinsInput.value = String(mins);
  };

  airlineSelect.addEventListener('change', updateAirlineInfo);
  sourceSelect.addEventListener('change', updateDestinationOptions);
  destSelect.addEventListener('change', validateRoute);
  depTimeInput.addEventListener('change', syncDurationFromTimes);
  arrTimeInput.addEventListener('change', syncDurationFromTimes);

  form.addEventListener('reset', () => {
    setTimeout(() => {
      destSelect.setCustomValidity('');
      updateAirlineInfo();
      updateDestinationOptions();
      predictionOutput.innerHTML =
        '<p class="placeholder-state">Choisissez votre compagnie, le trajet et les escales, puis cliquez sur <strong>« Prédire le prix du billet »</strong>.</p>';
    });
  });

  form.addEventListener('submit', (event) => {
    event.preventDefault();
    validateRoute();

    if (!form.checkValidity()) {
      const firstInvalid = form.querySelector<HTMLElement>(':invalid');
      firstInvalid?.focus();
      return;
    }

    const dateParts = parseDateInput(journeyDateInput.value);
    const depParts = parseTimeInput(depTimeInput.value);
    const arrParts = parseTimeInput(arrTimeInput.value);
    const checkedStop = form.querySelector<HTMLInputElement>('input[name="totalStops"]:checked');

    if (!dateParts || !depParts || !arrParts || !checkedStop) {
      return;
    }

    const query: FlightQuery = {
      airline: airlineSelect.value,
      source: sourceSelect.value,
      destination: destSelect.value,
      totalStops: checkedStop.value,
      journeyDay: dateParts.day,
      journeyMonth: dateParts.month,
      depHour: depParts.hour,
      depMinute: depParts.minute,
      arrivalHour: arrParts.hour,
      arrivalMinute: arrParts.minute,
      durationHours: Number.parseInt(durHoursInput.value, 10),
      durationMins: Number.parseInt(durMinsInput.value, 10),
    };

    try {
      const result = predictFlightPrice(query, artifact);
      renderPredictionResult(
        predictionOutput,
        query,
        result.formattedPrice,
        result.normalizedDestination,
        result.observedRouteCount
      );
    } catch (err) {
      predictionOutput.textContent =
        err instanceof Error ? err.message : 'Erreur lors de la prédiction.';
    }
  });
}

void bootstrap();
