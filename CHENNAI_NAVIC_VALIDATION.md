# Chennai & NavIC Validation Report

## 1. Chennai-Only Operational Demonstration Configuration
- **Disclosure:** **Chennai, Tamil Nadu, India (`13.0827° N, 80.2707° E`)** is the prototype's configured operational demonstration area; the original PromptWars × TechSpark problem statement itself is location-agnostic.
- **Configured Bounds (`CHENNAI_BOUNDS` in `georef/positioning.py`):** `12.80..13.28 N`, `80.05..80.36 E`.
- **Enforcement:**
  - `validate_chennai_aoi(lat, lon)` raises `ValueError` for any out-of-bounds coordinate.
  - `app.py` restricts presets to Chennai sectors (`Chennai Central`, `Adyar / Velachery`, `Ennore / North Chennai`, `Tambaram / South Chennai`, `Custom Chennai Coordinates`), disables pipeline execution if coordinates fall outside `CHENNAI_BOUNDS`, and displays `st.error`.
  - `ingest/sample_data.py` & `ingest/loaders.py` center sample GIS layers, facilities (`Chennai General Hospital`, `North Chennai Relief Shelter`, `Chennai Port Helipad`, `NDRF Chennai Base Depot`), and GEE query bounds on Chennai.

## 2. NavIC Positioning (No GPS, Browser Geolocation, or GPRS Positioning)
- **Strict Exclusion:** Codebase contains zero GPS positioning sources, zero browser geolocation calls, and zero GPRS/network-derived positioning.
- **Receiver Provenance & Checksum Validation (`georef/positioning.py`):**
  - `parse_navic_nmea_file()` verifies NMEA-0183 XOR checksums (`_verify_nmea_checksum`), validates coordinates against `CHENNAI_BOUNDS`, and rejects GPS (`$GP*`) sentences.
  - **Talker ID alone is not trusted:** a bare `$GIGGA`/`$GIRMC` sentence without constellation/receiver provenance (`$GIGSV` with `>= 4` satellites, `$GITXT` with `NAVIC`, or explicit `receiver_id`) is rejected (`returns None`).
  - Live NavIC connectivity is **never simulated**. Without a verified receiver feed, `pipeline.py` and `app.py` display `"Offline positioning (configured Chennai reference coordinates 13.0827, 80.2707 & georeferenced control points; no live NavIC feed detected)"`.
- **NavIC Real-World Accuracy:** **Not measured** (no physical NavIC hardware receiver attached).

## 3. Georeferencing Calculation & Accuracy Separation
- **Method (`georef/camera.py`):** Converts UAV pose (`lat, lon, alt_m, yaw_deg, pitch_deg, roll_deg`) and camera intrinsics (`fx, fy, cx, cy`) via NED-to-ENU rotation matrices into a unit 3D ray, intersects with flat ground plane `U = ground_alt_m`, and converts ENU `(east_m, north_m)` back to WGS84 via local ellipsoid radii (`haversine_m` error metric).
- **Synthetic Evaluation (`eval/metrics.py` + `data/samples/georef_eval.json`):**
  - Cases: `25` synthetic forward-projected points across altitudes `55–165 m`, yaw `0–360°`, pitch `-90..-40°`, roll `-12..+12°` with `0.1 px` rounding.
  - Measured synthetic error: **`0.0096 m` mean**, `0.0326 m` max (synthetic benchmark PASS `<= 10.0 m`).
- **Real-World Validation Status:** **NOT TESTED** — the `0.0096 m` synthetic result only validates mathematical correctness under flat-ground pinhole assumptions and **does not demonstrate real-world <=10 m accuracy** over terrain relief, gimbal calibration drift, or real NavIC receiver noise.
