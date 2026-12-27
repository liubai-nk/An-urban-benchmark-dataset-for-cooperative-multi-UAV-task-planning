import assert from 'node:assert/strict';
import test from 'node:test';
import { createDemo } from '../lib/demo.ts';
import {
  checkConnectivity,
  filterObstacleBuildings,
  indexBuildings,
  pathHitsBuildings,
  parseImport,
  serializeNetwork,
  validateReferenceMap,
} from '../lib/editor.ts';

const bounds = { min_x: -725, min_y: -480, max_x: 725, max_y: 480 };
const file = () => serializeNetwork(createDemo().graph, bounds, {});
test('demo has a connected, collision-free editable network', () => {
  const { city, graph } = createDemo();
  validateReferenceMap(city);
  const index = indexBuildings(
    filterObstacleBuildings(
      city.building_features.filter((b) => b.feature_type !== 'water'),
      30,
      2,
    ),
  );
  assert.equal(checkConnectivity(graph).connected, true);
  for (const road of graph.roads)
    assert.equal(pathHitsBuildings(road.geometry, index), false);
});
test('JSON round trip preserves geometry and rewrites nonsequential junction IDs', () => {
  const { graph } = createDemo();
  graph.junctions[0].id = 'west';
  graph.roads[0].start_intersection_id = 'west';
  const data = JSON.parse(JSON.stringify(serializeNetwork(graph, bounds, {})));
  data.road_segments[0].length = 99999;
  const next = parseImport(data, bounds, true).graph;
  assert.equal(next.junctions[0].id, 'J1');
  assert.equal(next.roads[0].start_intersection_id, 'J1');
  assert.deepEqual(
    next.roads.map((r) => r.geometry),
    graph.roads.map((r) => r.geometry),
  );
  assert.ok(Math.abs(next.roads[0].length - graph.roads[0].length) < 1e-8);
  assert.equal(checkConnectivity(next).connected, true);
});
test('invalid IDs, endpoints and line coordinates are rejected before replacing the graph', () => {
  for (const mutate of [
    (m) => m.intersection_nodes.push(m.intersection_nodes[0]),
    (m) => m.road_segments.push(m.road_segments[0]),
    (m) => (m.intersection_nodes[0].x = '0'),
    (m) => (m.road_segments[0].geometry = []),
    (m) => (m.road_segments[0].geometry[1] = [800, 0]),
    (m) => (m.road_segments[0].geometry[1] = [0, NaN]),
    (m) => (m.road_segments[0].geometry[0] = [1, 1]),
    (m) => (m.road_segments[0].start_intersection_id = 'bad'),
  ]) {
    const data = file();
    mutate(data);
    assert.throws(() => parseImport(data, bounds, true));
  }
});
test('spatial tree agrees with scanning all polygons across split boundaries', () => {
  const blocks = Array.from({ length: 90 }, (_, i) => {
    const x = (i % 10) * 20,
      y = Math.floor(i / 10) * 20;
    return {
      polygon: [
        [x, y],
        [x + 10, y],
        [x + 10, y + 10],
        [x, y + 10],
      ],
    };
  });
  const tree = indexBuildings(blocks);
  const individual = blocks.map((b) => indexBuildings([b]));
  for (let i = 0; i < 400; i++) {
    const a = (i * 13) % 211,
      b = (i * 7) % 183;
    const path = [
      [a, b],
      [a + (i % 11), b - (i % 15)],
    ];
    assert.equal(
      pathHitsBuildings(path, tree),
      individual.some((one) => pathHitsBuildings(path, one)),
    );
  }
});
test('courtyards are clear, but contact with their edges is blocked', () => {
  const index = indexBuildings([
    {
      polygon: [
        [0, 0],
        [0, 50],
        [50, 50],
        [50, 0],
      ],
      holes: [
        [
          [10, 10],
          [40, 10],
          [40, 40],
          [10, 40],
        ],
      ],
    },
  ]);
  assert.equal(
    pathHitsBuildings(
      [
        [15, 15],
        [35, 35],
      ],
      index,
    ),
    false,
  );
  assert.equal(
    pathHitsBuildings(
      [
        [15, 15],
        [40, 35],
      ],
      index,
    ),
    true,
  );
});
