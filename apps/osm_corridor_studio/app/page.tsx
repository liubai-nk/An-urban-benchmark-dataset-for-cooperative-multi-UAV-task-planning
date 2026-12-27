'use client';

import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Download,
  Folder,
  LocateFixed,
  MousePointer2,
  Hand,
  Redo2,
  Trash2,
  Undo2,
  Upload,
  ShieldCheck,
  Plus,
  Minus,
  Layers3,
  Settings2,
  PanelRight,
  X,
  CircleHelp,
  Keyboard,
  Magnet,
  CircleDot,
  Waypoints,
  Route,
  Building2,
  Waves,
  Drone,
  Spline,
  Scan,
  Map as MapIcon,
  CheckCircle2,
  CircleAlert,
} from 'lucide-react';
import { Guide, Measure, Layer } from '@/components/editor-controls';
import { MapArt } from '@/components/map-art';
import { useMapCanvas } from '@/components/use-map-canvas';
import { createDemo } from '@/lib/demo';
import { Button } from '@/components/ui/button';
import {
  AlertDialog,
  AlertDialogAction,
  AlertDialogCancel,
  AlertDialogContent,
  AlertDialogDescription,
  AlertDialogFooter,
  AlertDialogHeader,
  AlertDialogTitle,
  AlertDialogTrigger,
} from '@/components/ui/alert-dialog';

import {
  type XY,
  type Mode,
  type Junction,
  type Road,
  type Building,
  type ReferenceNode,
  type Graph,
  type CityData,
  type View,
  type MapBounds,
  type Selection,
  pointWithinBounds,
  distanceToSegment,
  polylineLength,
  largestConnectedRoadComponent,
  checkConnectivity,
  filterObstacleBuildings,
  indexBuildings,
  pathHitsBuildings,
  getMaximumFlightAltitude,
  parseImport,
  exportAllowed,
  serializeNetwork,
} from '@/lib/editor';

declare global {
  interface Document {
    readonly modelContext?: {
      registerTool: (
        tool: {
          name: string;
          title: string;
          description: string;
          inputSchema: object;
          annotations?: {
            readOnlyHint?: boolean;
            untrustedContentHint?: boolean;
          };
          execute: (input: unknown) => unknown;
        },
        options?: { signal?: AbortSignal },
      ) => void | Promise<void>;
    };
  }
}

const EMPTY_GRAPH: Graph = { junctions: [], roads: [] };
const TOOL_LABELS: Record<Mode, string> = {
  select: 'Select',
  pan: 'Pan',
  junction: 'Add junction',
  road: 'Draw corridor',
};
const TOOL_HINTS: Record<Mode, string> = {
  select: 'Click a feature to inspect it or drag a junction to move it.',
  road: 'Click a junction to start. Add waypoints, then click another junction.',
  junction: 'Click inside the map to place a junction.',
  pan: 'Drag to pan the map. Scroll to zoom.',
};
const TOOL_KEYS: Record<Mode, string> = {
  select: 'V',
  pan: 'H',
  junction: 'J',
  road: 'C',
};

function downloadJson(filename: string, value: unknown) {
  const blob = new Blob([JSON.stringify(value, null, 2)], {
    type: 'application/json',
  });
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement('a');
  anchor.href = url;
  anchor.download = filename;
  anchor.click();
  URL.revokeObjectURL(url);
}

export default function Home() {
  const coordinatesRef = useRef<HTMLSpanElement>(null);
  const fileRef = useRef<HTMLInputElement>(null);
  const viewportRef = useRef<HTMLDivElement>(null);
  const dragRef = useRef<{
    kind: 'pan' | 'junction';
    id?: string;
    x: number;
    y: number;
    view?: View;
    moved?: boolean;
  } | null>(null);
  const buildingIndexRef = useRef<ReturnType<typeof indexBuildings>>(
    indexBuildings([]),
  );
  const boundsRef = useRef<MapBounds>({
    min_x: -1600,
    min_y: -1250,
    max_x: 1600,
    max_y: 1250,
  });
  const hasCityRef = useRef(false);
  const [hasCity, setHasCity] = useState(false);
  const [dimensions, setDimensions] = useState({ width: 900, height: 700 });
  const [buildings, setBuildings] = useState<Building[]>([]);
  const [waterFeatures, setWaterFeatures] = useState<Building[]>([]);
  const [removedBoundaryBuildings, setRemovedBoundaryBuildings] = useState(0);
  const [referenceNodes, setReferenceNodes] = useState<ReferenceNode[]>([]);
  const [referenceRoads, setReferenceRoads] = useState<Road[]>([]);
  const [cityMeta, setCityMeta] = useState<CityData['map_meta']>({});
  const [bounds, setBounds] = useState({
    min_x: -1600,
    min_y: -1250,
    max_x: 1600,
    max_y: 1250,
  });
  const [graph, setGraph] = useState<Graph>(EMPTY_GRAPH);
  const graphRef = useRef<Graph>(EMPTY_GRAPH);
  const [history, setHistory] = useState<Graph[]>([]);
  const [future, setFuture] = useState<Graph[]>([]);
  const [mode, setMode] = useState<Mode>('select');
  const [layerSettings, setLayerSettings] = useState(false);
  const [collapsed, setCollapsed] = useState(false);
  const [mapName, setMapName] = useState('Untitled map');
  const [loading, setLoading] = useState(false);
  const [dropping, setDropping] = useState(false);
  const [showBuildings, setShowBuildings] = useState(true);
  const [showWater, setShowWater] = useState(true);
  const helpRef = useRef<HTMLDialogElement>(null);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [selection, setSelection] = useState<Selection>(null);
  const [draft, setDraft] = useState<{ startId: string; points: XY[] } | null>(
    null,
  );
  const [cursorWorld, setCursorWorld] = useState<XY>([0, 0]);
  const [view, setView] = useState<View>({ cx: 0, cy: 0, scale: 0.25 });
  const [buildingOpacity, setBuildingOpacity] = useState(100);
  const [lowAltitude, setLowAltitude] = useState(30);
  const [heightRedundancy, setHeightRedundancy] = useState(2);
  const [roadWidthThreshold, setRoadWidthThreshold] = useState(0);
  const [referenceOpacity, setReferenceOpacity] = useState(72);
  const [showReferenceRoads, setShowReferenceRoads] = useState(true);
  const [showReferenceJunctions, setShowReferenceJunctions] = useState(true);
  const [snapToReference, setSnapToReference] = useState(true);
  const [validation, setValidation] = useState<{
    graph: Graph;
    obstacles: Building[];
    failedIds: string[];
    connectivity: ReturnType<typeof checkConnectivity>;
    issues: string;
  } | null>(null);
  const [status, setStatus] = useState('Ready to import');
  const obstacleHeightThreshold = lowAltitude - heightRedundancy;
  const obstacleHeightCeiling = lowAltitude + heightRedundancy;
  const obstacleBuildings = useMemo(
    () => filterObstacleBuildings(buildings, lowAltitude, heightRedundancy),
    [buildings, lowAltitude, heightRedundancy],
  );
  const collisionIndex = useMemo(
    () => indexBuildings(obstacleBuildings),
    [obstacleBuildings],
  );
  const maximumAltitude = useMemo(
    () => getMaximumFlightAltitude(buildings, lowAltitude),
    [buildings, lowAltitude],
  );
  const widthFilteredReferenceRoads = useMemo(
    () =>
      referenceRoads.filter((road) => {
        const width = Number(road.width);
        return !Number.isFinite(width) || width > roadWidthThreshold;
      }),
    [referenceRoads, roadWidthThreshold],
  );
  const buildingFilteredReferenceRoads = useMemo(
    () =>
      widthFilteredReferenceRoads.filter(
        (road) => !pathHitsBuildings(road.geometry, collisionIndex),
      ),
    [widthFilteredReferenceRoads, collisionIndex],
  );
  const visibleReferenceRoads = useMemo(
    () => largestConnectedRoadComponent(buildingFilteredReferenceRoads),
    [buildingFilteredReferenceRoads],
  );
  const visibleReferenceNodeIds = useMemo(
    () =>
      new Set(
        visibleReferenceRoads.flatMap((road) => [
          road.start_intersection_id,
          road.end_intersection_id,
        ]),
      ),
    [visibleReferenceRoads],
  );
  const visibleReferenceNodes = useMemo(
    () => referenceNodes.filter((node) => visibleReferenceNodeIds.has(node.id)),
    [referenceNodes, visibleReferenceNodeIds],
  );
  const maximumRoadWidth = useMemo(
    () =>
      Math.max(
        30,
        Math.ceil(
          Math.max(
            roadWidthThreshold,
            referenceRoads.reduce(
              (max, road) =>
                Number.isFinite(Number(road.width))
                  ? Math.max(max, Number(road.width))
                  : max,
              0,
            ),
          ) / 5,
        ) * 5,
      ),
    [referenceRoads, roadWidthThreshold],
  );

  useEffect(() => {
    graphRef.current = graph;
  }, [graph]);
  useEffect(() => {
    boundsRef.current = bounds;
  }, [bounds]);
  useEffect(() => {
    buildingIndexRef.current = collisionIndex;
  }, [collisionIndex]);

  useEffect(() => {
    const context = document.modelContext;
    if (!context?.registerTool) return;
    const lifecycle = new AbortController();
    const register = (tool: Parameters<typeof context.registerTool>[0]) => {
      void Promise.resolve(
        context.registerTool(tool, { signal: lifecycle.signal }),
      ).catch(() => undefined);
    };
    register({
      name: 'get_corridor_map_summary',
      title: 'Get network summary',
      description:
        'Read the current junction and corridor counts without modifying the map.',
      inputSchema: {
        type: 'object',
        properties: {},
        additionalProperties: false,
      },
      annotations: { readOnlyHint: true, untrustedContentHint: false },
      execute: () => ({
        mapLoaded: hasCityRef.current,
        junctionCount: graphRef.current.junctions.length,
        roadCount: graphRef.current.roads.length,
      }),
    });
    register({
      name: 'add_manual_junction',
      title: 'Add a junction',
      description:
        'Add a junction to the current map using local coordinates in meters.',
      inputSchema: {
        type: 'object',
        properties: {
          x: { type: 'number' },
          y: { type: 'number' },
          id: { type: 'string' },
        },
        required: ['x', 'y'],
        additionalProperties: false,
      },
      annotations: { readOnlyHint: false, untrustedContentHint: false },
      execute: (raw) => {
        if (!hasCityRef.current)
          throw new Error('Import a reference city map before editing.');
        const input = raw as { x?: unknown; y?: unknown; id?: unknown };
        if (
          typeof input.x !== 'number' ||
          typeof input.y !== 'number' ||
          !Number.isFinite(input.x) ||
          !Number.isFinite(input.y)
        )
          throw new Error('x and y must be finite numbers.');
        if (!pointWithinBounds([input.x, input.y], boundsRef.current))
          throw new Error('Junction coordinates are outside the map bounds.');
        const current = graphRef.current;
        const fallback = `J${Math.max(0, ...current.junctions.map((node) => Number(node.id.replace(/\D/g, '')) || 0)) + 1}`;
        const id =
          typeof input.id === 'string' && input.id.trim()
            ? input.id.trim()
            : fallback;
        if (current.junctions.some((node) => node.id === id))
          throw new Error(`Junction ${id} already exists.`);
        const junction: Junction = {
          id,
          x: Number(input.x),
          y: Number(input.y),
          node_type: 'manual_junction',
        };
        setHistory((items) => [...items.slice(-49), current]);
        setFuture([]);
        setGraph((value) => ({
          ...value,
          junctions: [...value.junctions, junction],
        }));
        setSelection({ type: 'junction', id });
        setStatus(`${id} added through the editor tool.`);
        return { id, x: junction.x, y: junction.y };
      },
    });
    register({
      name: 'add_manual_corridor',
      title: 'Add a corridor',
      description:
        'Connect two existing junctions. Optional intermediate points exclude the start and end junctions.',
      inputSchema: {
        type: 'object',
        properties: {
          startId: { type: 'string' },
          endId: { type: 'string' },
          id: { type: 'string' },
          intermediatePoints: {
            type: 'array',
            items: {
              type: 'array',
              items: { type: 'number' },
              minItems: 2,
              maxItems: 2,
            },
          },
        },
        required: ['startId', 'endId'],
        additionalProperties: false,
      },
      annotations: { readOnlyHint: false, untrustedContentHint: false },
      execute: (raw) => {
        if (!hasCityRef.current)
          throw new Error('Import a reference city map before editing.');
        const input = raw as {
          startId?: unknown;
          endId?: unknown;
          id?: unknown;
          intermediatePoints?: unknown;
        };
        if (
          typeof input.startId !== 'string' ||
          typeof input.endId !== 'string' ||
          input.startId === input.endId
        )
          throw new Error('Two different junction IDs are required.');
        const current = graphRef.current;
        const start = current.junctions.find(
          (node) => node.id === input.startId,
        );
        const end = current.junctions.find((node) => node.id === input.endId);
        if (!start || !end)
          throw new Error('The start or end junction does not exist.');
        const fallback = `R${Math.max(0, ...current.roads.map((road) => Number(road.id.replace(/\D/g, '')) || 0)) + 1}`;
        const id =
          typeof input.id === 'string' && input.id.trim()
            ? input.id.trim()
            : fallback;
        if (current.roads.some((road) => road.id === id))
          throw new Error(`Corridor ${id} already exists.`);
        const intermediate = Array.isArray(input.intermediatePoints)
          ? input.intermediatePoints.map((point) => {
              if (
                !Array.isArray(point) ||
                point.length !== 2 ||
                !point.every(Number.isFinite)
              )
                throw new Error(
                  'Intermediate points must be numeric [x, y] pairs.',
                );
              return [Number(point[0]), Number(point[1])] as XY;
            })
          : [];
        const geometry: XY[] = [
          [start.x, start.y],
          ...intermediate,
          [end.x, end.y],
        ];
        if (
          geometry.some((point) => !pointWithinBounds(point, boundsRef.current))
        )
          throw new Error('Corridor coordinates are outside the map bounds.');
        if (pathHitsBuildings(geometry, buildingIndexRef.current))
          throw new Error(
            'This corridor intersects a building and cannot be added.',
          );
        const road: Road = {
          id,
          start_intersection_id: start.id,
          end_intersection_id: end.id,
          geometry,
          length: polylineLength(geometry),
        };
        setHistory((items) => [...items.slice(-49), current]);
        setFuture([]);
        setGraph((value) => ({ ...value, roads: [...value.roads, road] }));
        setSelection({ type: 'road', id });
        setStatus(`${id} added through the editor tool.`);
        return { id, startId: start.id, endId: end.id, lengthM: road.length };
      },
    });
    return () => lifecycle.abort();
  }, []);

  const fitBounds = useCallback(
    (nextBounds: typeof bounds, size = dimensions) => {
      const mapWidth = Math.max(1, nextBounds.max_x - nextBounds.min_x);
      const mapHeight = Math.max(1, nextBounds.max_y - nextBounds.min_y);
      setView({
        cx: (nextBounds.min_x + nextBounds.max_x) / 2,
        cy: (nextBounds.min_y + nextBounds.max_y) / 2,
        scale: Math.min(size.width / mapWidth, size.height / mapHeight),
      });
    },
    [dimensions],
  );

  const loadCity = useCallback(
    (city: CityData) => {
      const nextBounds = city.map_meta?.bounds_local ?? {
        min_x: -(city.width ?? 3000) / 2,
        min_y: -(city.height ?? 2400) / 2,
        max_x: (city.width ?? 3000) / 2,
        max_y: (city.height ?? 2400) / 2,
      };
      const sourceFeatures = city.building_features ?? [];
      const sourceWaterFeatures = sourceFeatures.filter(
        (feature) =>
          feature.feature_type === 'water' || feature.building_type === 'water',
      );
      const sourceBuildings = sourceFeatures.filter(
        (feature) =>
          feature.feature_type !== 'water' && feature.building_type !== 'water',
      );
      const edgeTolerance = Math.max(
        0.02,
        Math.max(
          nextBounds.max_x - nextBounds.min_x,
          nextBounds.max_y - nextBounds.min_y,
        ) * 1e-7,
      );
      const nextBuildings = sourceBuildings.filter(
        (building) =>
          !building.polygon.some(
            (point) =>
              Math.abs(point[0] - nextBounds.min_x) <= edgeTolerance ||
              Math.abs(point[0] - nextBounds.max_x) <= edgeTolerance ||
              Math.abs(point[1] - nextBounds.min_y) <= edgeTolerance ||
              Math.abs(point[1] - nextBounds.max_y) <= edgeTolerance,
          ),
      );
      const removedCount = sourceBuildings.length - nextBuildings.length;
      setBuildings(nextBuildings);
      setWaterFeatures(sourceWaterFeatures);
      setRemovedBoundaryBuildings(removedCount);
      setReferenceNodes(city.intersection_nodes ?? []);
      setReferenceRoads(
        (city.road_segments ?? []).map((road) => ({
          ...road,
          geometry: road.geometry.map(
            (point) => [Number(point[0]), Number(point[1])] as XY,
          ),
        })),
      );
      const sourceLowAltitude = Number(city.air_layers?.low?.z);
      if (Number.isFinite(sourceLowAltitude) && sourceLowAltitude >= 0)
        setLowAltitude(sourceLowAltitude);
      setBounds(nextBounds);
      setCityMeta(city.map_meta ?? {});
      hasCityRef.current = true;
      setHasCity(true);
      setMode('select');
      setCursorWorld([0, 0]);
      setGraph(EMPTY_GRAPH);
      setHistory([]);
      setFuture([]);
      setSelection(null);
      setDraft(null);
      setValidation(null);
      fitBounds(nextBounds);
      setStatus(
        `Map loaded · ${nextBuildings.length.toLocaleString('en-US')} buildings · ${sourceWaterFeatures.length.toLocaleString('en-US')} water features · ${(city.road_segments ?? []).length.toLocaleString('en-US')} OSM roads · ${(city.intersection_nodes ?? []).length.toLocaleString('en-US')} OSM junctions`,
      );
    },
    [fitBounds],
  );

  useEffect(() => {
    const element = viewportRef.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => {
      const width = Math.max(1, Math.floor(entry.contentRect.width));
      const height = Math.max(1, Math.floor(entry.contentRect.height));
      setDimensions({ width, height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const worldToScreen = useCallback(
    (point: XY): XY => [
      (point[0] - view.cx) * view.scale + dimensions.width / 2,
      dimensions.height / 2 - (point[1] - view.cy) * view.scale,
    ],
    [dimensions, view],
  );
  const screenToWorld = useCallback(
    (point: XY): XY => [
      (point[0] - dimensions.width / 2) / view.scale + view.cx,
      (dimensions.height / 2 - point[1]) / view.scale + view.cy,
    ],
    [dimensions, view],
  );
  const validationCurrent =
    validation?.graph === graph && validation?.obstacles === obstacleBuildings;
  const canExport = exportAllowed({
    hasCity,
    validationCurrent,
    validation,
    draft,
    graph,
  });
  const failedRoadIds = new Set(validationCurrent ? validation?.failedIds : []);

  const disconnectedRoadIds = new Set(
    validationCurrent ? validation?.connectivity.disconnectedRoadIds : [],
  );
  const disconnectedNodeIds = new Set(
    validationCurrent ? validation?.connectivity.disconnectedNodeIds : [],
  );

  if (validation && !validationCurrent) setValidation(null);

  const checkCorridors = () => {
    if (!hasCity) return;
    const failedIds = graph.roads
      .filter((road) => pathHitsBuildings(road.geometry, collisionIndex))
      .map((road) => road.id);
    const connectivity = checkConnectivity(graph);
    const issues = [
      failedIds.length
        ? `${failedIds.length} corridor(s) intersect obstacles`
        : '',
      connectivity.componentCount > 1
        ? `${connectivity.componentCount} disconnected components`
        : '',
      connectivity.isolatedCount
        ? `${connectivity.isolatedCount} isolated junction(s)`
        : '',
      connectivity.invalidRoadCount
        ? `${connectivity.invalidRoadCount} corridor(s) have missing endpoints`
        : '',
      !graph.junctions.length ? 'The network is empty' : '',
    ]
      .filter(Boolean)
      .join('; ');
    setValidation({
      graph,
      obstacles: obstacleBuildings,
      failedIds,
      connectivity,
      issues,
    });
    setStatus(
      issues
        ? `Validation failed: ${issues}. Red marks collisions; purple marks disconnected features. Edit and validate again.`
        : `Validation passed · ${graph.roads.length} collision-free corridors · All junctions connected · Ready to export`,
    );
  };

  const fitScale = Math.min(
    dimensions.width / Math.max(1, bounds.max_x - bounds.min_x),
    dimensions.height / Math.max(1, bounds.max_y - bounds.min_y),
  );
  const minScale = Math.min(0.025, fitScale / 2);
  const maxScale = Math.max(8, fitScale * 2);
  const zoomBy = (factor: number) =>
    setView((current) => ({
      ...current,
      scale: Math.max(minScale, Math.min(maxScale, current.scale * factor)),
    }));

  const draftOutOfBounds = useMemo(
    () => Boolean(draft && !pointWithinBounds(cursorWorld, bounds)),
    [bounds, cursorWorld, draft],
  );
  const draftBlocked = useMemo(
    () =>
      Boolean(
        draft &&
        (draftOutOfBounds ||
          pathHitsBuildings([...draft.points, cursorWorld], collisionIndex)),
      ),
    [collisionIndex, cursorWorld, draft, draftOutOfBounds],
  );

  const { baseRef, canvasRef } = useMapCanvas({
    dimensions,
    bounds,
    buildingOpacity,
    showBuildings,
    buildings,
    showWater,
    hasCity,
    obstacleBuildings,
    referenceOpacity,
    screenToWorld,
    showReferenceJunctions,
    showReferenceRoads,
    view,
    visibleReferenceNodes,
    visibleReferenceRoads,
    waterFeatures,
    worldToScreen,
    graph,
    draft,
    selection,
    draftBlocked,
    cursorWorld,
  });

  const snapshot = useCallback(() => {
    setHistory((items) => [...items.slice(-49), graph]);
    setFuture([]);
  }, [graph]);

  const findJunction = useCallback(
    (screen: XY) =>
      graph.junctions.find((junction) => {
        const point = worldToScreen([junction.x, junction.y]);
        return Math.hypot(point[0] - screen[0], point[1] - screen[1]) <= 12;
      }),
    [graph.junctions, worldToScreen],
  );

  const pointerPosition = (event: React.MouseEvent<HTMLCanvasElement>): XY => {
    const rect = event.currentTarget.getBoundingClientRect();
    return [event.clientX - rect.left, event.clientY - rect.top];
  };

  const addJunction = (point: XY) => {
    if (!pointWithinBounds(point, bounds)) {
      setStatus('Cannot add a junction outside the map bounds.');
      return;
    }
    let target = point;
    let snappedReference: ReferenceNode | undefined;
    if (snapToReference && showReferenceJunctions) {
      const screen = worldToScreen(point);
      let nearest = 12;
      for (const node of visibleReferenceNodes) {
        const candidate = worldToScreen([node.x, node.y]);
        const distance = Math.hypot(
          candidate[0] - screen[0],
          candidate[1] - screen[1],
        );
        if (
          distance <= nearest &&
          pointWithinBounds([node.x, node.y], bounds)
        ) {
          nearest = distance;
          snappedReference = node;
        }
      }
      if (snappedReference) target = [snappedReference.x, snappedReference.y];
    }
    const existing = graph.junctions.find(
      (node) =>
        Math.hypot(node.x - target[0], node.y - target[1]) <= 2 / view.scale,
    );
    if (existing) {
      setSelection({ type: 'junction', id: existing.id });
      setStatus(`${existing.id} already occupies this location.`);
      return;
    }
    snapshot();
    const nextNumber =
      Math.max(
        0,
        ...graph.junctions.map(
          (node) => Number(node.id.replace(/\D/g, '')) || 0,
        ),
      ) + 1;
    const next = {
      id: `J${nextNumber}`,
      x: target[0],
      y: target[1],
      node_type: 'manual_junction' as const,
    };
    setGraph((value) => ({ ...value, junctions: [...value.junctions, next] }));
    setSelection({ type: 'junction', id: next.id });
    setStatus(
      `${next.id} · x ${target[0].toFixed(2)} m, y ${target[1].toFixed(2)} m${snappedReference ? ` · Snapped to OSM ${snappedReference.id}` : ''}`,
    );
  };

  const finishRoad = (end: Junction) => {
    if (!draft || end.id === draft.startId) return;
    const start = graph.junctions.find((node) => node.id === draft.startId);
    if (!start) return;
    const geometry: XY[] = [
      [start.x, start.y],
      ...draft.points.slice(1),
      [end.x, end.y],
    ];
    if (pathHitsBuildings(geometry, collisionIndex)) {
      setStatus(
        'Cannot complete this corridor: it intersects a building. Adjust the waypoints to avoid it.',
      );
      return;
    }
    snapshot();
    const nextNumber =
      Math.max(
        0,
        ...graph.roads.map((road) => Number(road.id.replace(/\D/g, '')) || 0),
      ) + 1;
    const road: Road = {
      id: `R${nextNumber}`,
      start_intersection_id: start.id,
      end_intersection_id: end.id,
      geometry,
      length: polylineLength(geometry),
    };
    setGraph((value) => ({ ...value, roads: [...value.roads, road] }));
    setDraft(null);
    setSelection({ type: 'road', id: road.id });
    setStatus(`${road.id} completed · ${road.length.toFixed(1)} m`);
  };

  const onPointerDown = (event: React.PointerEvent<HTMLCanvasElement>) => {
    if (!hasCity || !event.isPrimary) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    const screen = pointerPosition(event);
    const world = screenToWorld(screen);
    const hit = findJunction(screen);
    if (draft) setCursorWorld(hit ? [hit.x, hit.y] : world);
    if (event.button === 1 || event.button === 2 || mode === 'pan') {
      dragRef.current = {
        kind: 'pan',
        x: event.clientX,
        y: event.clientY,
        view: { ...view },
      };
      return;
    }
    if (mode === 'junction') {
      addJunction(world);
      return;
    }
    if (mode === 'road') {
      if (!draft) {
        if (hit) {
          setValidation(null);
          setCursorWorld([hit.x, hit.y]);
          setDraft({ startId: hit.id, points: [[hit.x, hit.y]] });
          setSelection({ type: 'junction', id: hit.id });
          setStatus(
            `Starting at ${hit.id}. Click to add waypoints; click another junction to finish.`,
          );
        } else setStatus('Click a junction to start drawing a corridor.');
      } else if (hit) finishRoad(hit);
      else if (!pointWithinBounds(world, bounds))
        setStatus('Cannot place a waypoint outside the map bounds.');
      else if (pathHitsBuildings([...draft.points, world], collisionIndex))
        setStatus(
          'Cannot place this waypoint: the segment intersects a building.',
        );
      else
        setDraft((value) =>
          value ? { ...value, points: [...value.points, world] } : value,
        );
      return;
    }
    if (hit) {
      setSelection({ type: 'junction', id: hit.id });
      dragRef.current = {
        kind: 'junction',
        id: hit.id,
        x: event.clientX,
        y: event.clientY,
      };
      return;
    }
    const tolerance = 8 / view.scale;
    const road = [...graph.roads]
      .reverse()
      .find((candidate) =>
        candidate.geometry
          .slice(1)
          .some(
            (point, index) =>
              distanceToSegment(world, candidate.geometry[index], point) <=
              tolerance,
          ),
      );
    setSelection(road ? { type: 'road', id: road.id } : null);
  };

  const onPointerMove = (event: React.PointerEvent<HTMLCanvasElement>) => {
    const screen = pointerPosition(event);
    const world = screenToWorld(screen);
    if (!hasCity || !event.isPrimary) return;
    if (coordinatesRef.current)
      coordinatesRef.current.textContent = `X ${world[0].toFixed(2)}   Y ${world[1].toFixed(2)} m`;
    if (draft) setCursorWorld(world);
    const drag = dragRef.current;
    if (!drag) return;
    if (drag.kind === 'pan' && drag.view) {
      setView({
        ...drag.view,
        cx: drag.view.cx - (event.clientX - drag.x) / drag.view.scale,
        cy: drag.view.cy + (event.clientY - drag.y) / drag.view.scale,
      });
    } else if (drag.kind === 'junction' && drag.id) {
      if (!pointWithinBounds(world, bounds)) {
        setStatus('Keep junctions within the map bounds.');
        return;
      }
      if (!drag.moved) {
        if (Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 3)
          return;
        snapshot();
        drag.moved = true;
        setStatus('Junction moved. Validate the updated network.');
      }
      setGraph((value) => ({
        junctions: value.junctions.map((node) =>
          node.id === drag.id ? { ...node, x: world[0], y: world[1] } : node,
        ),
        roads: value.roads.map((road) => {
          if (
            road.start_intersection_id !== drag.id &&
            road.end_intersection_id !== drag.id
          )
            return road;
          const geometry = road.geometry.map((point) => [...point] as XY);
          if (road.start_intersection_id === drag.id) geometry[0] = world;
          if (road.end_intersection_id === drag.id)
            geometry[geometry.length - 1] = world;
          return { ...road, geometry, length: polylineLength(geometry) };
        }),
      }));
    }
  };

  const onWheel = (event: React.WheelEvent<HTMLCanvasElement>) => {
    if (!hasCity) return;
    const screen = pointerPosition(event);
    const before = screenToWorld(screen);
    const nextScale = Math.max(
      minScale,
      Math.min(maxScale, view.scale * Math.exp(-event.deltaY * 0.0015)),
    );
    setView({
      scale: nextScale,
      cx: before[0] - (screen[0] - dimensions.width / 2) / nextScale,
      cy: before[1] + (screen[1] - dimensions.height / 2) / nextScale,
    });
  };

  const deleteSelection = useCallback(() => {
    if (!selection || draft) return;
    snapshot();
    if (selection.type === 'junction') {
      setGraph((value) => ({
        junctions: value.junctions.filter((node) => node.id !== selection.id),
        roads: value.roads.filter(
          (road) =>
            road.start_intersection_id !== selection.id &&
            road.end_intersection_id !== selection.id,
        ),
      }));
    } else
      setGraph((value) => ({
        ...value,
        roads: value.roads.filter((road) => road.id !== selection.id),
      }));
    setSelection(null);
    setStatus('Selection deleted.');
  }, [selection, snapshot, draft]);

  const undo = useCallback(() => {
    if (draft) {
      setDraft(
        draft.points.length === 1
          ? null
          : { ...draft, points: draft.points.slice(0, -1) },
      );
      setStatus(
        draft.points.length === 1
          ? 'Drawing canceled.'
          : 'Last waypoint removed.',
      );
      return;
    }
    const previous = history.at(-1);
    if (!previous) return;
    setFuture((items) => [graph, ...items]);
    setGraph(previous);
    setHistory((items) => items.slice(0, -1));
    setSelection(null);
    setDraft(null);
    setStatus('Edit undone.');
  }, [graph, history, draft]);
  const redo = useCallback(() => {
    if (draft) return;
    const next = future[0];
    if (!next) return;
    setHistory((items) => [...items, graph]);
    setGraph(next);
    setFuture((items) => items.slice(1));
    setSelection(null);
    setDraft(null);
    setStatus('Edit restored.');
  }, [future, graph, draft]);

  useEffect(() => {
    const keyboard = (event: KeyboardEvent) => {
      if (
        loading ||
        document.querySelector('dialog[open], [role="alertdialog"]')
      )
        return;
      const target = event.target;
      if (
        target instanceof HTMLElement &&
        (target.closest('input, textarea, select, [role="slider"]') ||
          target.isContentEditable)
      )
        return;
      if ((event.metaKey || event.ctrlKey) && event.key.toLowerCase() === 'z') {
        event.preventDefault();
        if (event.shiftKey) redo();
        else undo();
      } else if (
        (event.key === 'Delete' || event.key === 'Backspace') &&
        selection
      ) {
        event.preventDefault();
        deleteSelection();
      } else if (event.key === 'Escape') {
        setDraft(null);
        setSelection(null);

        setInspectorOpen(false);
        setStatus('Current action canceled.');
      } else if (hasCity && !event.metaKey && !event.ctrlKey && !event.altKey) {
        const tool = (Object.keys(TOOL_KEYS) as Mode[]).find(
          (value) => TOOL_KEYS[value].toLowerCase() === event.key.toLowerCase(),
        );
        if (tool) {
          setStatus(TOOL_HINTS[tool]);
          setMode(tool);
          setDraft(null);
        }
      }
    };
    window.addEventListener('keydown', keyboard);
    return () => window.removeEventListener('keydown', keyboard);
  }, [deleteSelection, hasCity, redo, selection, undo, loading]);

  const importFile = async (file: File) => {
    if (draft) {
      setStatus('Finish or cancel drawing before importing.');
      return;
    }
    if (loading) return;
    setLoading(true);
    try {
      const data = JSON.parse(await file.text());
      if (graph !== graphRef.current || bounds !== boundsRef.current)
        throw new Error('The map changed while reading. Please import again.');
      const result = parseImport(
        data,
        hasCity ? bounds : null,
        Boolean(graph.junctions.length || graph.roads.length),
      );
      if (result.kind === 'network') {
        snapshot();
        setGraph(result.graph);
        setSelection(null);
        setDraft(null);
        setValidation(null);
        setStatus(
          `Network loaded · ${file.name} · Undo to restore the previous network`,
        );
      } else {
        loadCity(result.city);
        setMapName(file.name);
        setStatus(`Reference map loaded · ${file.name}`);
      }
    } catch (error) {
      setStatus(
        `Import failed: ${error instanceof Error ? error.message : 'Select a valid city map JSON file.'}`,
      );
    } finally {
      setLoading(false);
    }
  };

  const exportCorridorMap = () => {
    if (!canExport) {
      setStatus('Finish drawing and validate the network before exporting.');
      return;
    }
    downloadJson(
      'manual_uav_corridor_map.json',
      serializeNetwork(graph, bounds, cityMeta),
    );
  };

  const selectedObject =
    selection?.type === 'junction'
      ? graph.junctions.find((node) => node.id === selection.id)
      : selection?.type === 'road'
        ? graph.roads.find((road) => road.id === selection.id)
        : null;

  const length = useMemo(
    () => graph.roads.reduce((n, r) => n + r.length, 0),
    [graph.roads],
  );
  const step = 10 ** Math.floor(Math.log10(100 / view.scale));
  const scaleMeters = Number(
    (
      step * (step * view.scale <= 20 ? 5 : step * view.scale <= 50 ? 2 : 1)
    ).toPrecision(3),
  );
  const openFile = () => fileRef.current?.click();
  const demo = () => {
    const { city, graph: sample } = createDemo();
    loadCity(city);
    setMapName('Riverside · Demo');
    setGraph(sample);
    setStatus('Synthetic demo · Drag a junction or validate the network.');
  };
  const statusText =
    !validationCurrent && status.startsWith('Validation ')
      ? 'Flight settings changed. Validate again before export.'
      : status;
  const error = status.startsWith('Import failed');
  return (
    <main>
      <div
        className={
          'editor-shell' +
          (collapsed ? ' collapsed' : '') +
          (inspectorOpen ? ' inspecting' : '')
        }
        onDragOver={(e) => {
          e.preventDefault();
          if (e.dataTransfer.types.includes('Files')) setDropping(true);
        }}
        onDragLeave={(e) => {
          if (!e.currentTarget.contains(e.relatedTarget as Node | null))
            setDropping(false);
        }}
        onDrop={(e) => {
          e.preventDefault();
          setDropping(false);
          const file = e.dataTransfer.files[0];
          if (file) void importFile(file);
        }}
      >
        <header className="topbar">
          <h1>
            <svg
              className="brand"
              viewBox="0 0 36 36"
              fill="none"
              aria-hidden="true"
            >
              <rect width="36" height="36" rx="6" fill="var(--primary)" />
              <path
                d="M7 25L15 13 22 22 29 10"
                stroke="white"
                strokeWidth="2.4"
                strokeLinejoin="round"
              />
              <g stroke="white" strokeWidth="2" fill="var(--primary)">
                <circle cx="7" cy="25" r="2.2" />
                <circle cx="15" cy="13" r="2.2" />
                <circle cx="22" cy="22" r="2.2" />
                <circle cx="29" cy="10" r="2.2" />
              </g>
            </svg>
            OSM Corridor Studio
          </h1>
          <div className="filename" title={mapName}>
            <Folder />
            <span>{mapName}</span>
          </div>
          <div className="history">
            <button
              className="icon"
              aria-label="Undo"
              title="Undo (Ctrl / ⌘ Z)"
              onClick={undo}
              disabled={!history.length && !draft}
            >
              <Undo2 />
            </button>
            <button
              className="icon"
              aria-label="Redo"
              title="Redo (Ctrl / ⌘ Shift Z)"
              onClick={redo}
              disabled={!future.length || Boolean(draft)}
            >
              <Redo2 />
            </button>
          </div>
          <input
            type="file"
            hidden
            ref={fileRef}
            accept=".json,application/json"
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = '';
              if (file) void importFile(file);
            }}
          />
          <button
            className="action"
            aria-label="Import map"
            title="Import map or corridor JSON"
            onClick={openFile}
          >
            <Upload />
            <span>
              Import<span className="wide"> map</span>
            </span>
          </button>
          <button
            className="action"
            aria-label="Validate network"
            title="Validate network"
            disabled={!graph.junctions.length || !!draft}
            onClick={checkCorridors}
          >
            <ShieldCheck />
            <span>
              Validate<span className="wide"> network</span>
            </span>
          </button>
          <button
            className="action primary"
            aria-label="Export JSON"
            title={
              canExport
                ? 'Download JSON'
                : 'Validate a connected network to enable export'
            }
            disabled={!canExport}
            onClick={exportCorridorMap}
          >
            <Download />
            <span>
              Export<span className="wide"> JSON</span>
            </span>
          </button>
          <button
            className="icon help"
            title="Editor guide"
            aria-label="Editor guide"
            onClick={() => helpRef.current?.showModal()}
          >
            <CircleHelp />
          </button>
          <button
            className="icon mobile"
            title="Inspector"
            aria-label="Toggle inspector"
            aria-expanded={inspectorOpen}
            onClick={() => setInspectorOpen(!inspectorOpen)}
          >
            <PanelRight />
          </button>
        </header>
        <div
          className={`map-viewport mode-${mode}${hasCity ? '' : ' is-empty'}`}
          ref={viewportRef}
        >
          <canvas aria-hidden="true" ref={baseRef} />
          <canvas
            ref={canvasRef}
            aria-label="Corridor editing map. Use the tools to place junctions and connect corridors."
            onContextMenu={(event) => event.preventDefault()}
            onPointerDown={onPointerDown}
            onPointerMove={onPointerMove}
            onPointerUp={() => {
              dragRef.current = null;
            }}
            onPointerCancel={() => {
              dragRef.current = null;
            }}
            onWheel={onWheel}
          />
          {validationCurrent && validation?.issues && (
            <svg
              className="collision-overlay"
              width={dimensions.width}
              height={dimensions.height}
              aria-hidden="true"
            >
              {graph.roads
                .filter(
                  (road) =>
                    failedRoadIds.has(road.id) ||
                    disconnectedRoadIds.has(road.id),
                )
                .map((road) => (
                  <polyline
                    key={road.id}
                    className={`collision-road ${failedRoadIds.has(road.id) ? '' : 'disconnected-road'}`}
                    points={road.geometry
                      .map((point) => worldToScreen(point).join(','))
                      .join(' ')}
                  />
                ))}
              {graph.junctions
                .filter((node) => disconnectedNodeIds.has(node.id))
                .map((node) => {
                  const [x, y] = worldToScreen([node.x, node.y]);
                  return (
                    <circle
                      key={node.id}
                      className="disconnected-node"
                      cx={x}
                      cy={y}
                      r={9}
                    />
                  );
                })}
            </svg>
          )}

          {!hasCity && (
            <div className="welcome">
              <MapArt />
              <h2>Open a city map</h2>
              <p>Choose a local JSON file or drop it on the map.</p>
              <div>
                <button className="action primary" onClick={openFile}>
                  <Upload />
                  Import city map
                </button>
                <button className="action" onClick={demo}>
                  <MapIcon />
                  Try demo
                </button>
              </div>
            </div>
          )}
          <nav className="dock tools" aria-label="Editing tools">
            {(
              [
                ['select', MousePointer2],
                ['pan', Hand],
                ['junction', CircleDot],
                ['road', Spline],
              ] as const
            ).map(([value, Icon]) => (
              <button
                key={value}
                className="icon"
                aria-label={TOOL_LABELS[value]}
                aria-pressed={mode === value}
                aria-keyshortcuts={TOOL_KEYS[value]}
                disabled={!hasCity}
                data-tip={TOOL_LABELS[value] + '  ·  ' + TOOL_KEYS[value]}
                onClick={() => {
                  setMode(value);
                  setDraft(null);
                  setStatus(TOOL_HINTS[value]);
                }}
              >
                <Icon />
              </button>
            ))}
            <hr />
            <button
              className="icon snap"
              aria-pressed={snapToReference}
              aria-label="Snap to OSM junctions"
              data-tip="Snap to OSM junctions"
              onClick={() => {
                if (!snapToReference) setShowReferenceJunctions(true);
                setSnapToReference(!snapToReference);
              }}
            >
              <Magnet />
            </button>
          </nav>
          <div className="dock zoom">
            <button
              className="icon"
              aria-label="Zoom in"
              title="Zoom in"
              disabled={!hasCity || view.scale >= maxScale}
              onClick={() => zoomBy(1.5)}
            >
              <Plus />
            </button>
            <button
              className="icon"
              aria-label="Zoom out"
              title="Zoom out"
              disabled={!hasCity || view.scale <= minScale}
              onClick={() => zoomBy(1 / 1.5)}
            >
              <Minus />
            </button>
            <hr />
            <button
              className="icon"
              aria-label="Fit to map"
              title="Fit to map"
              disabled={!hasCity}
              onClick={() => fitBounds(bounds)}
            >
              <Scan />
            </button>
          </div>
          {collapsed && (
            <button
              className="icon dock reopen"
              aria-label="Show inspector"
              onClick={() => setCollapsed(false)}
            >
              <PanelRight />
            </button>
          )}
          <div className="legend">
            <span>
              <i className="line" />
              Corridor
            </span>
            <span>
              <i className="point" />
              Junction
            </span>
            <span>
              <i className="building" />
              Building
            </span>
            <span>
              <i className="obstacle" />
              Obstacle
            </span>
            <span>
              <i className="water" />
              Water
            </span>
          </div>
          {hasCity && (
            <div className="scale">
              <span style={{ width: scaleMeters * view.scale }} />
              {scaleMeters} m
            </div>
          )}
          {draft && (
            <div className={'notice' + (draftBlocked ? ' danger' : '')}>
              {draftOutOfBounds
                ? 'Out of bounds'
                : draftBlocked
                  ? 'Building collision'
                  : 'Clear path'}{' '}
              · {draft.points.length - 1} waypoints
              <button
                className="icon"
                aria-label="Cancel drawing"
                onClick={() => {
                  setDraft(null);
                  setStatus('Drawing canceled.');
                }}
              >
                <X />
              </button>
            </div>
          )}
          {!draft && (error || (validationCurrent && validation?.issues)) && (
            <div role="alert" className="notice danger">
              {error
                ? status
                : validation?.issues +
                  ' · Red marks collisions, purple marks disconnections.'}
              <button
                className="icon"
                aria-label="Dismiss"
                onClick={() => {
                  if (!error) setValidation(null);
                  setStatus(hasCity ? 'Ready to edit' : 'Ready to import');
                }}
              >
                <X />
              </button>
            </div>
          )}
          {selectedObject && !draft && (
            <div className="selection dock">
              <strong>{selectedObject.id}</strong>
              <span>
                {'x' in selectedObject
                  ? `X ${selectedObject.x.toFixed(1)} · Y ${selectedObject.y.toFixed(1)} m`
                  : `${selectedObject.start_intersection_id} → ${selectedObject.end_intersection_id} · ${selectedObject.length.toFixed(1)} m · ${selectedObject.geometry.length - 2} waypoints`}
              </span>
              <button
                className="icon remove"
                title="Delete selection"
                aria-label="Delete selection"
                onClick={deleteSelection}
              >
                <Trash2 />
              </button>
              <button
                className="icon"
                aria-label="Deselect"
                onClick={() => setSelection(null)}
              >
                <X />
              </button>
            </div>
          )}
        </div>
        {inspectorOpen && (
          <button
            className="backdrop"
            aria-label="Close inspector"
            onClick={() => setInspectorOpen(false)}
          />
        )}
        <aside aria-label="Inspector">
          <div className="scroll-area">
            <section>
              <h2>
                <Waypoints />
                Network overview
                <button
                  className="icon desktop"
                  title="Hide inspector"
                  aria-label="Hide inspector"
                  onClick={() => setCollapsed(true)}
                >
                  <PanelRight />
                </button>
                <button
                  className="icon mobile"
                  aria-label="Close inspector"
                  onClick={() => setInspectorOpen(false)}
                >
                  <X />
                </button>
              </h2>
              <dl className="stats">
                <dt>Junctions</dt>
                <dd>{graph.junctions.length.toLocaleString('en-US')}</dd>
                <dt>Corridors</dt>
                <dd>{graph.roads.length.toLocaleString('en-US')}</dd>
                <dt>Total length</dt>
                <dd>
                  {length >= 1000
                    ? `${(length / 1000).toFixed(2)} km`
                    : `${Math.round(length)} m`}
                </dd>
              </dl>
              <output
                className={
                  'validation ' +
                  (canExport ? 'pass' : validationCurrent ? 'fail' : '')
                }
              >
                {canExport ? (
                  <CheckCircle2 />
                ) : validationCurrent ? (
                  <CircleAlert />
                ) : (
                  <ShieldCheck />
                )}
                {draft
                  ? 'Drawing corridor'
                  : canExport
                    ? 'Network validated'
                    : validationCurrent
                      ? 'Validation failed'
                      : 'Not validated'}
              </output>
            </section>
            <section>
              <h2>
                <Drone />
                Flight settings
              </h2>
              <Measure
                label="Flight altitude"
                value={lowAltitude}
                max={maximumAltitude}
                onChange={setLowAltitude}
              />
              <Measure
                label="Vertical clearance ±"
                value={heightRedundancy}
                step={0.25}
                max={10}
                onChange={setHeightRedundancy}
              />
              <div className="band">
                <span>Flight band</span>
                <b>
                  {Number(obstacleHeightThreshold.toFixed(2))} –{' '}
                  {Number(obstacleHeightCeiling.toFixed(2))} m
                </b>
              </div>
            </section>
            <section>
              <h2>
                <Layers3 />
                Reference layers
                <button
                  className="icon"
                  aria-label="Layer settings"
                  title="Layer settings"
                  aria-expanded={layerSettings}
                  onClick={() => setLayerSettings(!layerSettings)}
                >
                  <Settings2 />
                </button>
              </h2>
              <Layer
                name="Buildings"
                count={hasCity ? buildings.length : undefined}
                visible={showBuildings}
                toggle={setShowBuildings}
                Icon={Building2}
                color="var(--reference-node)"
              />
              <Layer
                name="Water"
                count={hasCity ? waterFeatures.length : undefined}
                visible={showWater}
                toggle={setShowWater}
                Icon={Waves}
                color="#51879b"
              />
              <Layer
                name="OSM roads"
                count={hasCity ? visibleReferenceRoads.length : undefined}
                visible={showReferenceRoads}
                toggle={setShowReferenceRoads}
                Icon={Route}
                color="var(--road)"
              />
              <Layer
                name="OSM junctions"
                count={hasCity ? visibleReferenceNodes.length : undefined}
                visible={showReferenceJunctions}
                toggle={(v) => {
                  setShowReferenceJunctions(v);
                  if (!v) setSnapToReference(false);
                }}
                Icon={CircleDot}
                color="var(--reference-node)"
              />
              {layerSettings && (
                <div className="filters">
                  <Measure
                    label="Minimum road width"
                    value={roadWidthThreshold}
                    step={0.25}
                    max={maximumRoadWidth}
                    onChange={setRoadWidthThreshold}
                  />
                  <Measure
                    label="Building opacity"
                    value={buildingOpacity}
                    unit="%"
                    max={100}
                    onChange={setBuildingOpacity}
                  />
                  <Measure
                    label="Reference opacity"
                    value={referenceOpacity}
                    unit="%"
                    max={100}
                    onChange={setReferenceOpacity}
                  />
                  <p>
                    Showing the largest connected set of roads wider than{' '}
                    {roadWidthThreshold} m, including unknown widths.{' '}
                    {widthFilteredReferenceRoads.length -
                      buildingFilteredReferenceRoads.length}{' '}
                    roads intersect obstacles.
                  </p>
                  <p>
                    {obstacleBuildings.length} of {buildings.length} buildings
                    overlap the flight band. Lighter buildings lie outside it.{' '}
                    {removedBoundaryBuildings} boundary footprints excluded ·{' '}
                    {referenceRoads.length} source roads. Hidden obstacles still
                    count during validation.
                  </p>
                </div>
              )}
              <label className="switch">
                Snap to OSM junctions
                <input
                  type="checkbox"
                  checked={snapToReference}
                  onChange={(e) => {
                    setSnapToReference(e.target.checked);
                    if (e.target.checked) setShowReferenceJunctions(true);
                  }}
                />
              </label>
            </section>
          </div>
          <AlertDialog>
            <AlertDialogTrigger
              render={
                <Button
                  variant="outline"
                  className="clear-button"
                  disabled={!graph.junctions.length || Boolean(draft)}
                />
              }
            >
              <Trash2 />
              Clear network
            </AlertDialogTrigger>
            <AlertDialogContent>
              <AlertDialogHeader>
                <AlertDialogTitle>Clear the entire network?</AlertDialogTitle>
                <AlertDialogDescription>
                  This removes all of your junctions and corridors. The
                  reference map stays in place. You can undo this action.
                </AlertDialogDescription>
              </AlertDialogHeader>
              <AlertDialogFooter>
                <AlertDialogCancel>Cancel</AlertDialogCancel>
                <AlertDialogAction
                  variant="destructive"
                  onClick={() => {
                    snapshot();
                    setGraph(EMPTY_GRAPH);
                    setSelection(null);
                    setDraft(null);
                    setStatus('Network cleared. Undo to restore it.');
                  }}
                >
                  Clear network
                </AlertDialogAction>
              </AlertDialogFooter>
            </AlertDialogContent>
          </AlertDialog>
        </aside>
        <footer>
          <output
            className={
              error || (validationCurrent && validation?.issues) || draftBlocked
                ? 'status invalid'
                : canExport
                  ? 'status valid'
                  : 'status'
            }
            title={statusText}
          >
            <i />
            {statusText}
          </output>
          <span className="coords">
            <LocateFixed />
            <span ref={coordinatesRef} key={mapName}>
              X — Y — m
            </span>
          </span>
          <a
            href="https://www.openstreetmap.org/copyright"
            target="_blank"
            rel="noreferrer"
          >
            © OpenStreetMap contributors
          </a>
          <button onClick={() => helpRef.current?.showModal()}>
            <Keyboard />
            Shortcuts
          </button>
        </footer>
        {loading && (
          <div className="drop loading" aria-live="polite">
            Reading map…
          </div>
        )}
        {dropping && (
          <div className="drop">
            <Upload />
            Drop a JSON file to import
          </div>
        )}
        <Guide dialog={helpRef} />
      </div>
    </main>
  );
}
