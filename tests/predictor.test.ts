import { describe, expect, it } from 'vitest';
import modelArtifact from '../public/model/flight_model.json';
import parityCasesData from './parity_cases.json';
import {
  type FlightModelArtifact,
  type FlightQuery,
  computeDurationFromTimes,
  encodeFlightFeatures,
  getValidDestinationsForSource,
  validateFlightQuery,
} from '../src/domain/flight.ts';
import { predictFlightPrice } from '../src/ml/predictor.ts';

interface ParityCase {
  readonly input: FlightQuery;
  readonly sklearnPrediction: number;
}

const artifact = modelArtifact as unknown as FlightModelArtifact;
const parityCases = parityCasesData as unknown as ParityCase[];

describe('Flight Price ML Model & Domain Logic', () => {
  it('exposes the exact 12 airlines from Data_Train.xlsx', () => {
    expect(artifact.airlines).toEqual([
      'Air Asia',
      'Air India',
      'GoAir',
      'IndiGo',
      'Jet Airways',
      'Jet Airways Business',
      'Multiple carriers',
      'Multiple carriers Premium economy',
      'SpiceJet',
      'Trujet',
      'Vistara',
      'Vistara Premium economy',
    ]);
  });

  it('matches scikit-learn RandomForestRegressor predictions within 0.5 INR on all parity cases', () => {
    expect(parityCases.length).toBeGreaterThan(5);
    for (const testCase of parityCases) {
      const result = predictFlightPrice(testCase.input, artifact);
      expect(Math.abs(result.priceInr - testCase.sklearnPrediction)).toBeLessThan(0.5);
    }
  });

  it('normalizes New Delhi to Delhi during feature encoding', () => {
    const queryBase: FlightQuery = {
      airline: 'IndiGo',
      source: 'Banglore',
      destination: 'New Delhi',
      totalStops: 'non-stop',
      journeyDay: 24,
      journeyMonth: 3,
      depHour: 22,
      depMinute: 20,
      arrivalHour: 1,
      arrivalMinute: 10,
      durationHours: 2,
      durationMins: 50,
    };
    const encodedNewDelhi = encodeFlightFeatures(queryBase, artifact);
    const encodedDelhi = encodeFlightFeatures({ ...queryBase, destination: 'Delhi' }, artifact);
    expect(encodedNewDelhi).toEqual(encodedDelhi);
  });

  it('rejects identical source and normalized destination', () => {
    const invalidQuery: FlightQuery = {
      airline: 'IndiGo',
      source: 'Delhi',
      destination: 'New Delhi',
      totalStops: 'non-stop',
      journeyDay: 15,
      journeyMonth: 5,
      depHour: 10,
      depMinute: 0,
      arrivalHour: 12,
      arrivalMinute: 30,
      durationHours: 2,
      durationMins: 30,
    };
    expect(validateFlightQuery(invalidQuery, artifact)).not.toBeNull();
    expect(() => predictFlightPrice(invalidQuery, artifact)).toThrow();
  });

  it('filters valid destinations per departure city and rejects non-existent routes', () => {
    expect(getValidDestinationsForSource('Delhi', artifact)).toEqual(['Cochin']);
    expect(getValidDestinationsForSource('Banglore', artifact)).toEqual(['Delhi', 'New Delhi']);
    expect(getValidDestinationsForSource('Mumbai', artifact)).toEqual(['Hyderabad']);

    const nonExistentRoute: FlightQuery = {
      airline: 'GoAir',
      source: 'Delhi',
      destination: 'Banglore',
      totalStops: '1 stop',
      journeyDay: 15,
      journeyMonth: 5,
      depHour: 9,
      depMinute: 30,
      arrivalHour: 12,
      arrivalMinute: 20,
      durationHours: 2,
      durationMins: 50,
    };
    expect(validateFlightQuery(nonExistentRoute, artifact)).not.toBeNull();
    expect(() => predictFlightPrice(nonExistentRoute, artifact)).toThrow();
  });

  it('computes overnight flight duration accurately', () => {
    expect(computeDurationFromTimes(22, 20, 1, 10)).toEqual({ hours: 2, mins: 50 });
    expect(computeDurationFromTimes(9, 30, 12, 20)).toEqual({ hours: 2, mins: 50 });
  });
});
