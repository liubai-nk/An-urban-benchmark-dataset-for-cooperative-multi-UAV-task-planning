import type {
  Building,
  CityData,
  Graph,
  ReferenceNode,
  Road,
  XY,
} from './editor';

// A synthetic neighborhood in local meters. No network or map tile requests.
export function createDemo(): { city: CityData; graph: Graph } {
  const buildings: Building[] = [];
  const nodes: ReferenceNode[] = [];
  const roads: Road[] = [];
  const id = (i: number, j: number) => `osm-${i}-${j}`;
  const xy = (i: number, j: number): XY => [i * 100 + j * 16, j * 100 - i * 9];
  const point = (i: number, j: number) => ({
    id: id(i, j),
    x: xy(i, j)[0],
    y: xy(i, j)[1],
  });
  for (let i = -6; i <= 6; i++) {
    for (let j = -4; j <= 4; j++) {
      nodes.push(point(i, j));
      for (const [dx, dy] of [
        [1, 0],
        [0, 1],
      ]) {
        if (i + dx > 6 || j + dy > 4) continue;
        roads.push({
          id: 's' + roads.length,
          start_intersection_id: id(i, j),
          end_intersection_id: id(i + dx, j + dy),
          geometry: [xy(i, j), xy(i + dx, j + dy)],
          length: Math.hypot(...xy(dx, dy)),
          width: (dx ? j : i) % 3 === 0 ? 18 : 9,
        });
      }
      if (i === 6 || j === 4 || i === 1 || (i === -3 && j === 1)) continue;
      const seed = Math.abs(i * 37 + j * 13);
      const cols = 2 + (seed % 2);
      const rows = 1 + (seed % 3);
      for (let col = 0; col < cols; col++)
        for (let row = 0; row < rows; row++) {
          const x = i + 0.09 + (col * 0.82) / cols,
            y = j + 0.09 + (row * 0.82) / rows;
          const w = 0.82 / cols - 0.05,
            h = 0.82 / rows - 0.05;
          buildings.push({
            height: 18 + ((seed + row * 17 + col * 13) % 54),
            polygon: [xy(x, y), xy(x + w, y), xy(x + w, y + h), xy(x, y + h)],
          });
        }
    }
  }
  const shore = Array.from(
    { length: 13 },
    (_, index) => 1.18 + 0.1 * Math.sin(index * 1.2),
  );
  buildings.push({
    feature_type: 'water',
    polygon: [
      ...shore.map((x, i) => xy(x, i - 6)),
      ...shore.map((x, i) => xy(x + 0.62, i - 6)).reverse(),
    ],
  });
  const junctions = [
    [-5, -2],
    [-3, 0],
    [-1, 0],
    [-1, 2],
    [2, 2],
    [4, 1],
    [4, -2],
    [0, -2],
  ].map(([x, y], i) => ({
    id: 'J' + (i + 1),
    x: xy(x, y)[0],
    y: xy(x, y)[1],
    node_type: 'manual_junction' as const,
  }));
  const connect = (a: number, b: number, ...via: XY[]) => {
    const start = junctions[a - 1],
      end = junctions[b - 1];
    const geometry: XY[] = [[start.x, start.y], ...via, [end.x, end.y]];
    return {
      id: 'R' + a,
      start_intersection_id: start.id,
      end_intersection_id: end.id,
      geometry,
      length: geometry
        .slice(1)
        .reduce(
          (length, [x, y], i) =>
            length + Math.hypot(x - geometry[i][0], y - geometry[i][1]),
          0,
        ),
    };
  };
  return {
    city: {
      width: 1450,
      height: 960,
      intersection_nodes: nodes,
      road_segments: roads,
      building_features: buildings,
      air_layers: { low: { z: 30 } },
      map_meta: { source: 'synthetic-demo' },
    },
    graph: {
      junctions,
      roads: [
        connect(1, 2, xy(-5, 0)),
        connect(2, 3),
        connect(3, 4),
        connect(4, 5),
        connect(5, 6, xy(4, 2)),
        connect(6, 7),
        connect(7, 8),
        connect(8, 3, xy(-1, -2)),
      ],
    },
  };
}
