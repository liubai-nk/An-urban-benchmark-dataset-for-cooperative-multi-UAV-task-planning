# OSM Corridor Studio

A local UAV corridor editor for designing connected networks on an OpenStreetMap
reference map. Place junctions, draw corridors, check building intersections and
network connectivity, then export a JSON network in local coordinates.

## Features

- Interactive map with pan, zoom, junction snapping, and editable corridor geometry.
- Flight altitude and height clearance controls for filtering building obstacles.
- Reference road filtering by width, building intersections, and connectivity.
- Collision and connectivity validation, with highlighted problem features.
- JSON import and export, selection details, and undo/redo.
- English interface, keyboard shortcuts, and collapsible panels on smaller screens.

## Run locally

Use Node.js 22.13 or later and npm:

```bash
npm ci
npm run dev
```

Open the local URL printed by the development server and choose **Import city
map**. You can also drop a JSON file on the workspace. **Try demo** generates a
synthetic neighborhood and an editable network locally. It uses no real map data.
For your own project, load your reference city map first, then optionally import a
previously exported corridor network using **Import map**. Network imports are
undoable. IDs must be unique, and each line must match its two junctions. Before changing reference maps, export your work if needed
and clear the current network. This prevents a map replacement from silently
discarding existing edits.

## Editing workflow

1. Set **Flight altitude** (`H`) and **Vertical clearance ±** (`Δ`). A building is
   an obstacle when its vertical interval intersects the flight band `[H − Δ,
H + Δ]`, including boundary contact: `height >= H − Δ && min_height <= H + Δ`.
2. Use **Add junction** to place endpoints within the map. Enable **Snap to OSM
   junctions** to align them with visible reference junctions.
3. Use **Draw corridor**. Click a starting junction, add optional intermediate
   waypoints, and click a different junction to finish. Drawing rejects segments
   that intersect obstacle buildings or leave the map.
4. Choose **Validate network**. All corridors must avoid obstacles and all junctions
   must belong to one connected network. Red marks collisions; purple marks
   disconnected features. Revalidate after editing.
5. Choose **Export JSON** when validation passes. Export uses the source map's local
   coordinates in meters, independent of the current zoom. Junction IDs are
   renumbered J1, J2, … and corridor endpoint references are updated.

Reference filters affect the displayed reference network without changing the
source data. Roads with unknown widths remain eligible. Only the largest
connected component that passes the filters is displayed.

| Shortcut               | Action                                                |
| ---------------------- | ----------------------------------------------------- |
| `V`                    | Select and move junctions                             |
| `H`                    | Pan the map                                           |
| `J`                    | Add a junction                                        |
| `C`                    | Draw a corridor                                       |
| `Ctrl/Cmd + Z`         | Undo                                                  |
| `Ctrl/Cmd + Shift + Z` | Redo                                                  |
| `Delete` / `Backspace` | Delete the selected feature                           |
| `Escape`               | Cancel drawing, clear the selection, and close panels |
| Mouse wheel            | Zoom around the pointer                               |

Use the floating toolbar to change tools. While drawing, Undo removes the most
recent waypoint. Right-drag pans without switching tools. Use the panel button to
show or hide the inspector. The settings button beside **Reference layers**
opens the width and opacity controls. Hiding a layer never disables collision
checks. Hiding OSM junctions turns snapping off.

## Reference map format and heights

Reference maps must include a `building_features` array and either positive
`width` / `height` dimensions (centered on the local origin) or valid
`map_meta.bounds_local` limits. Optional `intersection_nodes` and `road_segments`
provide the OSM reference network. Polygon and road coordinates must be finite
`[x, y]` pairs in local meters.

For each building, `height` is the top and `min_height` is the bottom of its
vertical interval. Both must use the same vertical reference as flight altitude.
The clearance applies above and below `H`; at `H = 30` and `Δ = 2`, the flight
band is `[28, 32]` meters. A structure spanning `[40, 60]` is excluded; one
spanning `[0, 28]` or `[32, 60]` is included because it touches a band boundary.

Missing, blank, negative, or invalid bottom heights use `0` meters. Unknown or
invalid top heights have no upper bound. Inverted intervals (`height <
min_height`) are retained conservatively. Use known `min_height` values to model
space below elevated structures; missing values cannot establish that space.
The building layer shows obstacles in light gray with a gray-blue outline.
Fainter buildings are outside the flight band and provide context only. The
same filtered obstacle set is used for reference-road filtering, drawing checks,
and export validation. Blue lines represent corridors and filled orange circles
represent junctions. Selection adds a dark blue outline without changing the
feature color.

A minimal reference map with one elevated structure:

```json
{
  "width": 1000,
  "height": 1000,
  "building_features": [
    {
      "id": "elevated-1",
      "polygon": [
        [40, 40],
        [80, 40],
        [80, 80],
        [40, 80]
      ],
      "height": 60,
      "min_height": 40
    }
  ],
  "intersection_nodes": [],
  "road_segments": []
}
```

## Checks and build

```bash
npm test
npm run lint
npm run typecheck
npm run build
npm start
```

`npm start` serves the built Cloudflare worker locally through Wrangler, so build
first. These commands do not publish a site.

## Project structure

- `app/page.tsx` — workspace, editing and history.
- `components/use-map-canvas.ts` — separate reference and editing canvases.
- `lib/editor.ts` — geometry, spatial index, connectivity, import and export.
- `lib/demo.ts` — deterministic local training map and sample network.
- `components/editor-controls.tsx` — measurements, visibility controls and shortcuts.
- `components/map-art.tsx` — inline isometric illustration.
- `tests/editor.test.mjs` — spatial index, demo and JSON round-trip tests.
- `app/globals.css` — interface theme and responsive layouts.
- `components/ui/` — the three UI components used by the editor.
- `lib/utils.ts` — shared class-name utilities.
- `tests/connectivity.test.mjs` — connectivity validation and export checks.
- `tests/obstacles.test.mjs` — vertical filtering, collisions, and reference-map validation.

Built with React, Vinext, Tailwind CSS, and Base UI. `env.d.ts` supplies Vinext's
Next-compatible declarations without requiring generated `.next` files.
Dependencies, generated declarations, build output, and local worker state are
ignored. TypeScript's incremental cache is stored in `node_modules/.cache/`.

Map data: © OpenStreetMap contributors. See the
[OpenStreetMap copyright and attribution information](https://www.openstreetmap.org/copyright).
