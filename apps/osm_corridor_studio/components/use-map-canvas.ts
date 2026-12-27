import { useEffect, useMemo, useRef } from 'react';
import type {
  XY,
  MapBounds,
  Graph,
  View,
  Road,
  Building,
  ReferenceNode,
  Selection,
} from '@/lib/editor';

type Size = { width: number; height: number };
type MapLayers = {
  dimensions: Size;
  bounds: MapBounds;
  buildingOpacity: number;
  showBuildings: boolean;
  showWater: boolean;
  hasCity: boolean;
  buildings: Building[];
  obstacleBuildings: Building[];
  referenceOpacity: number;
  screenToWorld: (point: XY) => XY;
  showReferenceJunctions: boolean;
  showReferenceRoads: boolean;
  view: View;
  visibleReferenceNodes: ReferenceNode[];
  visibleReferenceRoads: Road[];
  waterFeatures: Building[];
  worldToScreen: (point: XY) => XY;
  graph: Graph;
  draft: { points: XY[] } | null;
  selection: Selection;
  draftBlocked: boolean;
  cursorWorld: XY;
};

function prepareCanvas(canvas: HTMLCanvasElement | null, dimensions: Size) {
  if (!canvas) return;
  const dpr = window.devicePixelRatio || 1;
  const w = Math.round(dimensions.width * dpr);
  const h = Math.round(dimensions.height * dpr);
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
  const context = canvas.getContext('2d');
  if (!context) return;
  context.setTransform(dpr, 0, 0, dpr, 0, 0);
  context.clearRect(0, 0, dimensions.width, dimensions.height);
  return context;
}

// Only camera and reference layer changes invalidate the base canvas.
export function useMapCanvas({
  dimensions,
  bounds,
  buildingOpacity,
  showBuildings,
  showWater,
  hasCity,
  buildings,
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
}: MapLayers) {
  const baseRef = useRef<HTMLCanvasElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  // The height filter keeps the original feature references, including buildings without IDs.
  const backgroundBuildings = useMemo(() => {
    const obstacles = new Set(obstacleBuildings);
    return buildings.filter((building) => !obstacles.has(building));
  }, [buildings, obstacleBuildings]);
  useEffect(() => {
    const context = prepareCanvas(baseRef.current, dimensions);
    if (!context) return;
    if (!hasCity) return;
    const style = getComputedStyle(context.canvas);
    context.fillStyle = style.getPropertyValue('--background');
    context.fillRect(0, 0, dimensions.width, dimensions.height);
    const firstCorner = worldToScreen([bounds.min_x, bounds.min_y]);
    const secondCorner = worldToScreen([bounds.max_x, bounds.max_y]);
    const mapLeft = Math.min(firstCorner[0], secondCorner[0]);
    const mapTop = Math.min(firstCorner[1], secondCorner[1]);
    const mapWidth = Math.abs(secondCorner[0] - firstCorner[0]);
    const mapHeight = Math.abs(secondCorner[1] - firstCorner[1]);
    context.fillStyle = '#fff';
    context.fillRect(mapLeft, mapTop, mapWidth, mapHeight);
    context.save();
    context.beginPath();
    context.rect(mapLeft, mapTop, mapWidth, mapHeight);
    context.clip();

    const grid =
      view.scale < 0.05 || view.scale > 5
        ? 10 ** Math.round(Math.log10(50 / view.scale))
        : view.scale > 1
          ? 25
          : view.scale > 0.45
            ? 50
            : view.scale > 0.18
              ? 100
              : 250;
    context.strokeStyle = '#edf1f4';
    context.lineWidth = 0.65;
    context.fillStyle = '#788791';
    context.font = '11px ui-monospace, monospace';
    const left = screenToWorld([0, 0])[0];

    const bottom = screenToWorld([0, dimensions.height])[1];

    const labelStep = Math.max(1, Math.ceil(80 / (grid * view.scale)));
    for (let n = 0; n < dimensions.width / (grid * view.scale) + 2; n++) {
      const x = (Math.floor(left / grid) + n) * grid;
      const sx = worldToScreen([x, 0])[0];
      context.beginPath();
      context.moveTo(sx, 0);
      context.lineTo(sx, dimensions.height);
      context.stroke();
      if (Math.round(x / grid) % labelStep === 0) {
        context.fillText(`${x} m`, sx + 4, dimensions.height - 8);
      }
    }
    for (let n = 0; n < dimensions.height / (grid * view.scale) + 2; n++) {
      const y = (Math.floor(bottom / grid) + n) * grid;
      const sy = worldToScreen([0, y])[1];
      context.beginPath();
      context.moveTo(0, sy);
      context.lineTo(dimensions.width, sy);
      context.stroke();
    }

    const drawFootprints = (features: Building[]) => {
      for (const feature of features) {
        context.beginPath();
        for (const ring of [feature.polygon, ...(feature.holes ?? [])]) {
          ring.forEach((point, index) => {
            const [x, y] = worldToScreen(point);
            if (index === 0) context.moveTo(x, y);
            else context.lineTo(x, y);
          });
          context.closePath();
        }
        context.fill('evenodd');
        context.stroke();
      }
    };

    if (showWater) {
      context.fillStyle = style.getPropertyValue('--water');
      context.strokeStyle = '#9dcad9';
      context.lineWidth = 0.7;
      drawFootprints(waterFeatures);
    }

    if (showBuildings && buildingOpacity > 0) {
      context.fillStyle = style.getPropertyValue('--building');
      context.strokeStyle = style.getPropertyValue('--building-outline');
      context.lineWidth = 0.65;
      context.globalAlpha = (buildingOpacity / 100) * 0.4;
      drawFootprints(backgroundBuildings);
      context.globalAlpha = buildingOpacity / 100;
      drawFootprints(obstacleBuildings);
      context.globalAlpha = 1;
    }

    if (showReferenceRoads) {
      context.globalAlpha = referenceOpacity / 100;
      context.strokeStyle = style.getPropertyValue('--road');
      context.lineWidth = 0.65;
      context.lineCap = 'round';
      context.lineJoin = 'round';
      visibleReferenceRoads.forEach((road) => {
        context.beginPath();
        road.geometry.forEach((point, index) => {
          const [x, y] = worldToScreen(point);
          if (!index) context.moveTo(x, y);
          else context.lineTo(x, y);
        });
        context.stroke();
      });
      context.globalAlpha = 1;
    }

    if (showReferenceJunctions) {
      context.globalAlpha = Math.min(1, referenceOpacity / 80);
      context.fillStyle = style.getPropertyValue('--reference-node');
      visibleReferenceNodes.forEach((node) => {
        const [x, y] = worldToScreen([node.x, node.y]);
        context.beginPath();
        context.arc(x, y, view.scale > 0.35 ? 1.8 : 1.25, 0, Math.PI * 2);
        context.fill();
      });
      context.globalAlpha = 1;
    }

    context.restore();
    context.strokeStyle = style.getPropertyValue('--border');
    context.lineWidth = 1;
    context.strokeRect(mapLeft, mapTop, mapWidth, mapHeight);
  }, [
    bounds,
    buildingOpacity,
    showBuildings,
    showWater,
    dimensions,
    hasCity,
    backgroundBuildings,
    obstacleBuildings,
    referenceOpacity,
    screenToWorld,
    showReferenceJunctions,
    showReferenceRoads,
    view.scale,
    visibleReferenceNodes,
    visibleReferenceRoads,
    waterFeatures,
    worldToScreen,
  ]);

  const preview = draft ? cursorWorld : null;
  useEffect(() => {
    const context = prepareCanvas(canvasRef.current, dimensions);
    if (!context) return;
    const style = getComputedStyle(context.canvas);
    const corridor = style.getPropertyValue('--corridor');
    const selectedColor = style.getPropertyValue('--deep');
    const nodeColor = style.getPropertyValue('--junction');
    graph.roads.forEach((road) => {
      context.beginPath();
      road.geometry.forEach((point, index) => {
        const [x, y] = worldToScreen(point);
        if (!index) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      const selected = selection?.type === 'road' && selection.id === road.id;
      context.lineCap = 'round';
      context.lineJoin = 'round';
      // Keep feature colors stable on selection. The outer ring indicates focus.
      if (selected) {
        context.strokeStyle = selectedColor;
        context.lineWidth = 7;
        context.stroke();
      }
      context.strokeStyle = '#fff';
      context.lineWidth = 4.6;
      context.stroke();
      context.strokeStyle = corridor;
      context.lineWidth = 2.8;
      context.stroke();
    });

    if (draft && preview) {
      const points = [...draft.points, preview];
      context.beginPath();
      points.forEach((point, index) => {
        const [x, y] = worldToScreen(point);
        if (!index) context.moveTo(x, y);
        else context.lineTo(x, y);
      });
      context.setLineDash([7, 5]);
      context.strokeStyle = draftBlocked
        ? style.getPropertyValue('--collision')
        : selectedColor;
      context.lineWidth = 2.5;
      context.stroke();
      context.setLineDash([]);
    }

    graph.junctions.forEach((junction) => {
      const [x, y] = worldToScreen([junction.x, junction.y]);
      const selected =
        selection?.type === 'junction' && selection.id === junction.id;
      if (selected) {
        context.beginPath();
        context.arc(x, y, 6.2, 0, Math.PI * 2);
        context.strokeStyle = selectedColor;
        context.lineWidth = 2;
        context.stroke();
      }
      context.beginPath();
      context.arc(x, y, 4.4, 0, Math.PI * 2);
      context.fillStyle = nodeColor;
      context.fill();
      context.strokeStyle = '#fff';
      context.lineWidth = 1.4;
      context.stroke();
    });
  }, [
    dimensions,
    draft,
    preview,
    draftBlocked,
    graph,
    selection,
    worldToScreen,
  ]);

  return { baseRef, canvasRef };
}
