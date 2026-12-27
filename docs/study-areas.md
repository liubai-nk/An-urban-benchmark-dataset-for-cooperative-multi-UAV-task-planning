# Construct a new study area

1. Convert an OpenStreetMap extract with `uav-city convert-osm area.osm -o reference.json`. Check the study bounds, building heights and road widths. The four `supplement-*` commands support the local height sources described in the Figshare source register.
2. Open the reference JSON in [OSM Corridor Studio](../apps/osm_corridor_studio/README.md). Draw and validate a connected network, then export the corridor JSON. The editor runs locally with Node.js and npm.
3. Use `uav-city build-environment --help` to combine the reference and corridor files with a population raster and a wind GRIB file. Use `add-terrain` for a terrain grid where available. Obtain any original third-party inputs from the providers listed in `source_records.csv`. The released integrated environments already contain the fields needed for the benchmark.
4. Use `uav-city generate-data --help` to configure fleet size, capabilities, task placement, duration and precedence. The exact arguments for each published instance are recorded under `metadata/generation_parameters.json` in its study-area folder.

The data guide and source credits accompany the Figshare collection. Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright). The corridors and synthetic tasks support research and do not establish operational flight permissions.
