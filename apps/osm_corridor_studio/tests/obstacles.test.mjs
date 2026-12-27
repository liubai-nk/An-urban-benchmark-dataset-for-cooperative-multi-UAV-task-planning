import assert from 'node:assert/strict';
import test from 'node:test';
import * as editor from '../lib/editor.ts';
const footprint = [
  [0, 0],
  [10, 0],
  [10, 10],
  [0, 10],
];
const included = (heights, altitude = 30, clearance = 2) =>
  editor.filterObstacleBuildings(
    [{ polygon: footprint, ...heights }],
    altitude,
    clearance,
  ).length === 1;

test('obstacles must intersect the flight band, not just exceed its lower bound', () => {
  assert.equal(included({ height: 27.99 }), false);
  assert.equal(included({ height: 60, min_height: 40 }), false);
  assert.equal(included({ height: 60, min_height: 32.01 }), false);
  assert.equal(included({ height: 31, min_height: 29 }), true);
  assert.equal(included({ height: 60, min_height: 40 }, 45), true);
});

test('touching either boundary counts as an obstacle, including zero clearance', () => {
  assert.equal(included({ height: 28, min_height: 0 }), true);
  assert.equal(included({ height: 60, min_height: 32 }), true);
  assert.equal(included({ height: 30 }, 30, 0), true);
  assert.equal(included({ height: 60, min_height: 30 }, 30, 0), true);
  assert.equal(included({ height: 29.99 }, 30, 0), false);
});

test('unknown top heights are unbounded; bottom heights still limit overlap', () => {
  for (const height of [
    undefined,
    null,
    '',
    ' ',
    'unknown',
    NaN,
    Infinity,
    -1,
    false,
  ]) {
    assert.equal(included({ height }), true);
    assert.equal(included({ height, min_height: 40 }), false);
  }
  assert.equal(included({ height: '28', min_height: '0' }), true);
});

test('missing or invalid bottoms use ground level; inverted intervals stay conservative', () => {
  for (const min_height of [
    undefined,
    null,
    '',
    'unknown',
    NaN,
    Infinity,
    -1,
    false,
  ]) {
    assert.equal(included({ height: 60, min_height }), true);
    assert.equal(included({ height: 20, min_height }), false);
  }
  assert.equal(included({ height: 20, min_height: 40 }), true);
});

test('collision checks use the height-filtered footprint set', () => {
  const structure = { polygon: footprint, min_height: 40, height: 60 };
  const path = [
    [-1, 5],
    [11, 5],
  ];
  const blocked = (altitude) =>
    editor.pathHitsBuildings(
      path,
      editor.indexBuildings(
        editor.filterObstacleBuildings([structure], altitude, 2),
      ),
    );
  assert.equal(blocked(30), false);
  assert.equal(blocked(38), true);
  assert.equal(blocked(45), true);
  assert.equal(blocked(62), true);
  assert.equal(blocked(62.01), false);
});

test('unknown heights keep the altitude control finite; elevated bases extend its range', () => {
  const maximum = (buildings, altitude = 30) =>
    editor.getMaximumFlightAltitude(buildings, altitude);
  assert.equal(
    maximum([{ height: Infinity }, { height: null }, { height: 'Infinity' }]),
    100,
  );
  assert.equal(maximum([{ min_height: 144 }]), 150);
  assert.equal(maximum([{ height: 245 }]), 250);
  assert.equal(maximum([], 321), 330);
});

const city = (overrides = {}) => ({
  width: 1000,
  height: 1000,
  building_features: [],
  ...overrides,
});
test('reference maps need explicit bounds and valid footprints; no sample is required', () => {
  assert.doesNotThrow(() => editor.validateReferenceMap(city()));
  assert.doesNotThrow(() =>
    editor.validateReferenceMap({
      building_features: [{ polygon: footprint, height: 60, min_height: 40 }],
      map_meta: { bounds_local: { min_x: 0, min_y: 0, max_x: 10, max_y: 10 } },
    }),
  );
  assert.throws(() => editor.validateReferenceMap({}), /building_features/);
  assert.throws(
    () => editor.validateReferenceMap(city({ width: 0 })),
    /bounds_local/,
  );
  assert.throws(
    () =>
      editor.validateReferenceMap(
        city({
          map_meta: {
            bounds_local: { min_x: 5, min_y: 0, max_x: 1, max_y: 10 },
          },
        }),
      ),
    /Map bounds/,
  );
  assert.throws(
    () =>
      editor.validateReferenceMap(
        city({ building_features: [{ polygon: [[0, 0]] }] }),
      ),
    /footprints/,
  );
});

test('malformed reference lines and junctions are rejected before loading', () => {
  assert.throws(
    () =>
      editor.validateReferenceMap(
        city({ road_segments: [{ geometry: [[0, 0]] }] }),
      ),
    /roads/,
  );
  assert.throws(
    () =>
      editor.validateReferenceMap(
        city({ intersection_nodes: [{ x: NaN, y: 0 }] }),
      ),
    /junctions/,
  );
});

test('a saved corridor network needs a reference map', () => {
  assert.throws(
    () => editor.parseImport({ schema_version: '2.2-manual' }, null, false),
    /Import a reference city map/,
  );
});
test('a city import cannot discard an existing network', () => {
  assert.equal(editor.parseImport(city(), null, false).kind, 'city');
  assert.throws(
    () => editor.parseImport(city(), null, true),
    /Clear the current network/,
  );
});
