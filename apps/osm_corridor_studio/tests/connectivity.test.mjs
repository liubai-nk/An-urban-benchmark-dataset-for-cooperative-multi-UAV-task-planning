import assert from 'node:assert/strict';
import test from 'node:test';
import * as editor from '../lib/editor.ts';
const graph = (ids, edges) => ({
  junctions: ids.map((id) => ({ id, x: 0, y: 0 })),
  roads: edges.map(([start, end], i) => ({
    id: `R${i + 1}`,
    start_intersection_id: start,
    end_intersection_id: end,
  })),
});
const check = (ids, edges) => editor.checkConnectivity(graph(ids, edges));

test('connected chain and cycle pass regardless of edge direction', () => {
  assert.equal(
    check(
      ['a', 'b', 'c'],
      [
        ['b', 'a'],
        ['c', 'b'],
      ],
    ).connected,
    true,
  );
  assert.equal(
    check(
      ['a', 'b', 'c'],
      [
        ['a', 'b'],
        ['b', 'c'],
        ['c', 'a'],
      ],
    ).connected,
    true,
  );
});
test('empty graph, one isolated node, and self-loop fail', () => {
  assert.equal(check([], []).connected, false);
  for (const edges of [[], [['a', 'a']]]) {
    const result = check(['a'], edges);
    assert.equal(result.connected, false);
    assert.deepEqual(result.disconnectedNodeIds, ['a']);
  }
});
test('isolated nodes and small components are marked, main component is not', () => {
  const result = check(
    ['a', 'b', 'c', 'd', 'e', 'f'],
    [
      ['a', 'b'],
      ['b', 'c'],
      ['d', 'e'],
    ],
  );
  assert.equal(result.connected, false);
  assert.equal(result.componentCount, 3);
  assert.equal(result.isolatedCount, 1);
  assert.deepEqual(result.disconnectedNodeIds.sort(), ['d', 'e', 'f']);
  assert.deepEqual(result.disconnectedRoadIds, ['R3']);
});
test('equal components choose a stable main component; co-located nodes remain disconnected', () => {
  const result = check(
    ['a', 'b', 'c', 'd'],
    [
      ['a', 'b'],
      ['c', 'd'],
    ],
  );
  assert.equal(result.connected, false);
  assert.deepEqual(result.disconnectedNodeIds, ['c', 'd']);
});
test('adding a bridge passes; deleting it fails', () => {
  const edges = [
    ['a', 'b'],
    ['c', 'd'],
  ];
  assert.equal(check(['a', 'b', 'c', 'd'], edges).connected, false);
  assert.equal(
    check(['a', 'b', 'c', 'd'], [...edges, ['b', 'c']]).connected,
    true,
  );
});
test('missing endpoint blocks export and marks the broken road', () => {
  const result = check(
    ['a', 'b'],
    [
      ['a', 'b'],
      ['a', 'missing'],
    ],
  );
  assert.equal(result.connected, false);
  assert.equal(result.invalidRoadCount, 1);
  assert.deepEqual(result.disconnectedRoadIds, ['R2']);
});
test('export requires current collision-free connected validation and no draft', () => {
  const evaluate = (overrides = {}) =>
    editor.exportAllowed({
      hasCity: true,
      validationCurrent: true,
      validation: { failedIds: [], connectivity: { connected: true } },
      draft: null,
      graph: { junctions: [{}] },
      ...overrides,
    });
  assert.equal(evaluate(), true);
  assert.equal(evaluate({ hasCity: false }), false);
  assert.equal(evaluate({ validationCurrent: false }), false);
  assert.equal(evaluate({ draft: {} }), false);
  assert.equal(
    evaluate({
      validation: { failedIds: [], connectivity: { connected: false } },
    }),
    false,
  );
  assert.equal(
    evaluate({
      validation: { failedIds: ['R1'], connectivity: { connected: true } },
    }),
    false,
  );
});
