export type XY = [number, number];
export type Mode = 'select' | 'pan' | 'junction' | 'road';
export type Junction = {
  id: string;
  x: number;
  y: number;
  node_type: 'manual_junction';
};
export type Road = {
  id: string;
  start_intersection_id: string;
  end_intersection_id: string;
  geometry: XY[];
  length: number;
  width?: number;
};
export type Building = {
  id?: string;
  polygon: XY[];
  holes?: XY[][];
  height?: number | null;
  min_height?: number | null;
  building_type?: string;
  feature_type?: string;
  water_type?: string;
};
export type ReferenceNode = { id: string; x: number; y: number };
export type Graph = { junctions: Junction[]; roads: Road[] };
export type CityData = {
  width?: number;
  height?: number;
  building_features?: Building[];
  intersection_nodes?: Array<{ id: string; x: number; y: number }>;
  road_segments?: Road[];
  air_layers?: { low?: { z?: number }; high?: { z?: number } };
  map_meta?: Record<string, unknown> & {
    bounds_local?: {
      min_x: number;
      min_y: number;
      max_x: number;
      max_y: number;
    };
  };
};
export type View = { cx: number; cy: number; scale: number };
export type MapBounds = {
  min_x: number;
  min_y: number;
  max_x: number;
  max_y: number;
};
export type Selection = { type: 'junction' | 'road'; id: string } | null;
type Box = {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
};

export function pointWithinBounds(point: XY, bounds: MapBounds) {
  return (
    point[0] >= bounds.min_x &&
    point[0] <= bounds.max_x &&
    point[1] >= bounds.min_y &&
    point[1] <= bounds.max_y
  );
}

export function distanceToSegment(point: XY, a: XY, b: XY) {
  const dx = b[0] - a[0];
  const dy = b[1] - a[1];
  const denominator = dx * dx + dy * dy;
  if (!denominator) return Math.hypot(point[0] - a[0], point[1] - a[1]);
  const t = Math.max(
    0,
    Math.min(
      1,
      ((point[0] - a[0]) * dx + (point[1] - a[1]) * dy) / denominator,
    ),
  );
  return Math.hypot(point[0] - (a[0] + t * dx), point[1] - (a[1] + t * dy));
}

export function polylineLength(points: XY[]) {
  return points
    .slice(1)
    .reduce(
      (total, point, index) =>
        total +
        Math.hypot(point[0] - points[index][0], point[1] - points[index][1]),
      0,
    );
}

export function largestConnectedRoadComponent(roads: Road[]) {
  if (roads.length <= 1) return roads;
  const roadsByNode = new Map<string, number[]>();
  roads.forEach((road, roadIndex) => {
    [road.start_intersection_id, road.end_intersection_id].forEach((nodeId) => {
      const connectedRoads = roadsByNode.get(nodeId) ?? [];
      connectedRoads.push(roadIndex);
      roadsByNode.set(nodeId, connectedRoads);
    });
  });

  const visited = new Set<number>();
  let largestRoadIndexes: number[] = [];
  let largestNodeCount = -1;
  let largestTotalLength = -1;
  roads.forEach((_, startIndex) => {
    if (visited.has(startIndex)) return;
    const queue = [startIndex];
    const roadIndexes: number[] = [];
    const nodeIds = new Set<string>();
    let totalLength = 0;
    visited.add(startIndex);
    while (queue.length) {
      const roadIndex = queue.pop();
      if (roadIndex === undefined) break;
      const currentRoad = roads[roadIndex];
      roadIndexes.push(roadIndex);
      totalLength +=
        Number(currentRoad.length) || polylineLength(currentRoad.geometry);
      [
        currentRoad.start_intersection_id,
        currentRoad.end_intersection_id,
      ].forEach((nodeId) => {
        if (nodeIds.has(nodeId)) return;
        nodeIds.add(nodeId);
        (roadsByNode.get(nodeId) ?? []).forEach((neighborIndex) => {
          if (!visited.has(neighborIndex)) {
            visited.add(neighborIndex);
            queue.push(neighborIndex);
          }
        });
      });
    }
    if (
      nodeIds.size > largestNodeCount ||
      (nodeIds.size === largestNodeCount &&
        roadIndexes.length > largestRoadIndexes.length) ||
      (nodeIds.size === largestNodeCount &&
        roadIndexes.length === largestRoadIndexes.length &&
        totalLength > largestTotalLength)
    ) {
      largestRoadIndexes = roadIndexes;
      largestNodeCount = nodeIds.size;
      largestTotalLength = totalLength;
    }
  });
  return largestRoadIndexes.map((roadIndex) => roads[roadIndex]);
}

// Connectivity follows endpoint IDs; crossing lines alone do not create a junction.
export function checkConnectivity(graph: Graph) {
  const neighbors = new Map(
    graph.junctions.map((node) => [node.id, new Set<string>()]),
  );
  const invalidRoadIds: string[] = [];
  for (const road of graph.roads) {
    const start = neighbors.get(road.start_intersection_id);
    const end = neighbors.get(road.end_intersection_id);
    if (!start || !end) {
      invalidRoadIds.push(road.id);
      continue;
    }
    if (road.start_intersection_id === road.end_intersection_id) continue;
    start.add(road.end_intersection_id);
    end.add(road.start_intersection_id);
  }
  const visited = new Set<string>();
  const components: string[][] = [];
  for (const node of graph.junctions) {
    if (visited.has(node.id)) continue;
    const queue = [node.id];
    const component: string[] = [];
    visited.add(node.id);
    while (queue.length) {
      const id = queue.pop()!;
      component.push(id);
      for (const neighbor of neighbors.get(id)!) {
        if (!visited.has(neighbor)) {
          visited.add(neighbor);
          queue.push(neighbor);
        }
      }
    }
    components.push(component);
  }
  // Equal-sized components use insertion order to choose one main component.
  components.sort((a, b) => b.length - a.length);
  const isolatedIds = graph.junctions
    .filter((node) => !neighbors.get(node.id)!.size)
    .map((node) => node.id);
  const disconnectedIds = new Set([
    ...components.slice(1).flat(),
    ...isolatedIds,
  ]);
  const disconnectedRoadIds = graph.roads
    .filter(
      (road) =>
        disconnectedIds.has(road.start_intersection_id) ||
        disconnectedIds.has(road.end_intersection_id),
    )
    .map((road) => road.id);
  return {
    connected:
      components.length === 1 &&
      isolatedIds.length === 0 &&
      invalidRoadIds.length === 0,
    componentCount: components.length,
    isolatedCount: isolatedIds.length,
    disconnectedNodeIds: [...disconnectedIds],
    disconnectedRoadIds: [
      ...new Set([...disconnectedRoadIds, ...invalidRoadIds]),
    ],
    invalidRoadCount: invalidRoadIds.length,
  };
}

function orientation(a: XY, b: XY, c: XY) {
  return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
}

function pointOnSegment(point: XY, a: XY, b: XY) {
  return (
    Math.abs(orientation(a, b, point)) < 1e-8 &&
    point[0] >= Math.min(a[0], b[0]) - 1e-8 &&
    point[0] <= Math.max(a[0], b[0]) + 1e-8 &&
    point[1] >= Math.min(a[1], b[1]) - 1e-8 &&
    point[1] <= Math.max(a[1], b[1]) + 1e-8
  );
}

function segmentsIntersect(a: XY, b: XY, c: XY, d: XY) {
  const o1 = orientation(a, b, c);
  const o2 = orientation(a, b, d);
  const o3 = orientation(c, d, a);
  const o4 = orientation(c, d, b);
  if (
    ((o1 > 0 && o2 < 0) || (o1 < 0 && o2 > 0)) &&
    ((o3 > 0 && o4 < 0) || (o3 < 0 && o4 > 0))
  )
    return true;
  return (
    pointOnSegment(c, a, b) ||
    pointOnSegment(d, a, b) ||
    pointOnSegment(a, c, d) ||
    pointOnSegment(b, c, d)
  );
}

function pointInPolygon(point: XY, polygon: XY[]) {
  let inside = false;
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i];
    const b = polygon[j];
    if (pointOnSegment(point, a, b)) return true;
    if (
      a[1] > point[1] !== b[1] > point[1] &&
      point[0] < ((b[0] - a[0]) * (point[1] - a[1])) / (b[1] - a[1]) + a[0]
    )
      inside = !inside;
  }
  return inside;
}

export function validateReferenceMap(city: CityData) {
  if (!city || !Array.isArray(city.building_features)) {
    throw new Error('A reference map must include a building_features array.');
  }
  const limits = city.map_meta?.bounds_local;
  if (limits) {
    if (
      ![limits.min_x, limits.min_y, limits.max_x, limits.max_y].every(
        Number.isFinite,
      ) ||
      limits.min_x >= limits.max_x ||
      limits.min_y >= limits.max_y
    ) {
      throw new Error(
        'Map bounds must be finite and have positive width and height.',
      );
    }
  } else if (
    !Number.isFinite(city.width) ||
    !Number.isFinite(city.height) ||
    Number(city.width) <= 0 ||
    Number(city.height) <= 0
  ) {
    throw new Error(
      'A reference map needs bounds_local or positive width and height.',
    );
  }
  const validPoint = (point: unknown) =>
    Array.isArray(point) && point.length === 2 && point.every(Number.isFinite);
  const validRing = (ring: unknown) =>
    Array.isArray(ring) && ring.length >= 3 && ring.every(validPoint);
  if (
    city.building_features.some(
      (building) =>
        !building ||
        !validRing(building.polygon) ||
        (building.holes != null &&
          (!Array.isArray(building.holes) || !building.holes.every(validRing))),
    )
  ) {
    throw new Error(
      'Building footprints must contain valid polygon coordinates.',
    );
  }
  if (
    city.road_segments != null &&
    (!Array.isArray(city.road_segments) ||
      city.road_segments.some(
        (road) =>
          !road ||
          !Array.isArray(road.geometry) ||
          road.geometry.length < 2 ||
          !road.geometry.every(validPoint),
      ))
  ) {
    throw new Error('Reference roads must contain valid line coordinates.');
  }
  if (
    city.intersection_nodes != null &&
    (!Array.isArray(city.intersection_nodes) ||
      city.intersection_nodes.some(
        (node) => !node || !Number.isFinite(node.x) || !Number.isFinite(node.y),
      ))
  ) {
    throw new Error(
      'Reference junctions must contain finite x and y coordinates.',
    );
  }
}

export function parseObstacleHeight(value: unknown): number | null {
  if (typeof value !== 'number' && typeof value !== 'string') return null;
  if (typeof value === 'string' && !value.trim()) return null;
  const height = Number(value);
  return Number.isFinite(height) && height >= 0 ? height : null;
}

export function filterObstacleBuildings(
  buildings: Building[],
  lowAltitude: number,
  heightRedundancy: number,
) {
  const lower = lowAltitude - heightRedundancy;
  const upper = lowAltitude + heightRedundancy;
  return buildings.filter((building) => {
    const height = parseObstacleHeight(building.height) ?? Infinity;
    const minHeight = parseObstacleHeight(building.min_height) ?? 0;
    // An inverted interval is malformed; retain it rather than assume clear space.
    if (height < minHeight) return true;
    return height >= lower && minHeight <= upper;
  });
}

export function getMaximumFlightAltitude(
  buildings: Building[],
  lowAltitude: number,
) {
  let maximum = Math.max(100, lowAltitude);
  for (const building of buildings) {
    maximum = Math.max(
      maximum,
      parseObstacleHeight(building.height) ?? 0,
      parseObstacleHeight(building.min_height) ?? 0,
    );
  }
  return Math.ceil(maximum / 10) * 10;
}

type Footprint = Box & { polygon: XY[]; holes: XY[][] };
type SpatialNode = Box & ({ items: Footprint[] } | { children: SpatialNode[] });

// Split the longest axis so short segments can skip whole groups of city blocks.
function buildTree(items: Footprint[]): SpatialNode {
  const box = {
    minX: Infinity,
    minY: Infinity,
    maxX: -Infinity,
    maxY: -Infinity,
  };
  for (const item of items) {
    box.minX = Math.min(box.minX, item.minX);
    box.minY = Math.min(box.minY, item.minY);
    box.maxX = Math.max(box.maxX, item.maxX);
    box.maxY = Math.max(box.maxY, item.maxY);
  }
  if (items.length <= 12) return { ...box, items };
  const axis = box.maxX - box.minX > box.maxY - box.minY ? 'minX' : 'minY';
  items.sort((a, b) => a[axis] - b[axis]);
  const mid = items.length >> 1;
  return {
    ...box,
    children: [buildTree(items.slice(0, mid)), buildTree(items.slice(mid))],
  };
}

export function indexBuildings(buildings: Building[]): SpatialNode {
  const footprints = buildings.map(({ polygon, holes }) => {
    let minX = Infinity,
      minY = Infinity,
      maxX = -Infinity,
      maxY = -Infinity;
    for (const [x, y] of polygon) {
      minX = Math.min(minX, x);
      minY = Math.min(minY, y);
      maxX = Math.max(maxX, x);
      maxY = Math.max(maxY, y);
    }
    return { polygon, holes: holes ?? [], minX, minY, maxX, maxY };
  });
  return buildTree(footprints);
}

function outside(box: Box, area: Box) {
  return (
    area.maxX < box.minX ||
    area.minX > box.maxX ||
    area.maxY < box.minY ||
    area.minY > box.maxY
  );
}

export function pathHitsBuildings(points: XY[], index: SpatialNode) {
  for (let pathIndex = 1; pathIndex < points.length; pathIndex += 1) {
    const a = points[pathIndex - 1];
    const b = points[pathIndex];
    const minX = Math.min(a[0], b[0]);
    const maxX = Math.max(a[0], b[0]);
    const minY = Math.min(a[1], b[1]);
    const maxY = Math.max(a[1], b[1]);
    const area = { minX, minY, maxX, maxY };
    const pending = [index];
    while (pending.length) {
      const node = pending.pop()!;
      if (outside(node, area)) continue;
      if ('children' in node) {
        pending.push(...node.children);
        continue;
      }
      for (const building of node.items) {
        if (outside(building, area)) continue;
        // Courtyard interiors are clear; every outer/hole boundary still blocks.
        const insideBuilding = (point: XY) =>
          pointInPolygon(point, building.polygon) &&
          !building.holes.some((hole) => pointInPolygon(point, hole));
        if (insideBuilding(a) || insideBuilding(b)) return true;
        for (const ring of [building.polygon, ...building.holes]) {
          for (let edgeIndex = 0; edgeIndex < ring.length; edgeIndex += 1) {
            const previous = (edgeIndex + ring.length - 1) % ring.length;
            if (segmentsIntersect(a, b, ring[previous], ring[edgeIndex]))
              return true;
          }
        }
      }
    }
  }
  return false;
}

export function exportAllowed({
  hasCity,
  validationCurrent,
  validation,
  draft,
  graph,
}: {
  hasCity: boolean;
  validationCurrent: boolean;
  validation: {
    failedIds: string[];
    connectivity: { connected: boolean };
  } | null;
  draft: object | null;
  graph: Graph;
}) {
  return Boolean(
    hasCity &&
    validationCurrent &&
    validation?.failedIds.length === 0 &&
    validation.connectivity.connected &&
    !draft &&
    graph.junctions.length,
  );
}

export function parseImport(
  data: CityData & { schema_version?: string },
  bounds: MapBounds | null,
  hasNetwork: boolean,
) {
  if (!String(data?.schema_version ?? '').includes('manual')) {
    validateReferenceMap(data);
    if (hasNetwork)
      throw new Error(
        'Clear the current network before changing reference maps. Export your work first if needed.',
      );
    return { kind: 'city', city: data } as const;
  }
  if (!bounds)
    throw new Error(
      'Import a reference city map before loading a corridor network.',
    );
  if (
    !Array.isArray(data.intersection_nodes) ||
    !Array.isArray(data.road_segments)
  )
    throw new Error('A network needs junction and corridor arrays.');
  const nodes = new Map<string, Junction>();
  const validId = (id: unknown) =>
    typeof id === 'string' && id.trim().length > 0;
  for (const node of data.intersection_nodes) {
    if (!validId(node?.id) || nodes.has(node.id))
      throw new Error('Junction IDs must be unique nonempty strings.');
    if (
      !Number.isFinite(node.x) ||
      !Number.isFinite(node.y) ||
      !pointWithinBounds([node.x, node.y], bounds)
    )
      throw new Error('Expected finite junction coordinates inside the map.');
    nodes.set(node.id, { ...node, node_type: 'manual_junction' });
  }
  const ids = new Set<string>();
  const roads = data.road_segments.map((road) => {
    if (!validId(road?.id) || ids.has(road.id))
      throw new Error('Corridor IDs must be unique nonempty strings.');
    ids.add(road.id);
    const start = nodes.get(road.start_intersection_id),
      end = nodes.get(road.end_intersection_id);
    if (!start || !end || start === end)
      throw new Error('Each corridor needs two distinct existing junctions.');
    const line = road.geometry;
    if (
      !Array.isArray(line) ||
      line.length < 2 ||
      !line.every(
        (point) =>
          Array.isArray(point) &&
          point.length === 2 &&
          point.every(Number.isFinite) &&
          pointWithinBounds(point, bounds),
      )
    )
      throw new Error(
        'Expected at least two valid corridor points inside the map.',
      );
    const last = line[line.length - 1];
    if (
      line[0][0] !== start.x ||
      line[0][1] !== start.y ||
      last[0] !== end.x ||
      last[1] !== end.y
    )
      throw new Error('Corridor geometry must match its junctions.');
    return { ...road, length: polylineLength(line) };
  });
  return {
    kind: 'network' as const,
    graph: { junctions: [...nodes.values()], roads },
  };
}

export function serializeNetwork(
  graph: Graph,
  bounds: MapBounds,
  cityMeta: CityData['map_meta'],
) {
  const nodeIds = new Map(
    graph.junctions.map((node, index) => [node.id, `J${index + 1}`]),
  );
  return {
    schema_version: '2.2-manual',
    width: bounds.max_x - bounds.min_x,
    height: bounds.max_y - bounds.min_y,
    intersection_nodes: graph.junctions.map((node) => ({
      ...node,
      id: nodeIds.get(node.id)!,
    })),
    road_segments: graph.roads.map((road) => ({
      id: road.id,
      start_intersection_id: nodeIds.get(road.start_intersection_id)!,
      end_intersection_id: nodeIds.get(road.end_intersection_id)!,
      start: { x: road.geometry[0][0], y: road.geometry[0][1] },
      end: { x: road.geometry.at(-1)?.[0], y: road.geometry.at(-1)?.[1] },
      geometry: road.geometry,
      length: polylineLength(road.geometry),
    })),
    building_features: [],
    map_meta: {
      ...cityMeta,
      bounds_local: bounds,
      network_simplification: {
        mode: 'manual',
        corridor_nodes: graph.junctions.length,
        corridor_segments: graph.roads.length,
      },
    },
  };
}
