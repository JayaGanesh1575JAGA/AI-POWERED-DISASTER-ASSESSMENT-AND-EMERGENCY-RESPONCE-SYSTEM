"""Tests for georef/camera.py and georef/georeference.py."""
from __future__ import annotations

import json

import pytest

from config import get_settings
from georef.camera import (
    CameraIntrinsics,
    UAVPose,
    haversine_m,
    pixel_to_latlon,
    project_latlon_to_pixel,
)
from georef.georeference import georeference_detection
from georef.positioning import CHENNAI_LAT, CHENNAI_LON, parse_navic_nmea_file, resolve_positioning
from ingest.sample_data import generate_all


def test_roundtrip_projection_and_eval_threshold():
    generate_all()
    intr = CameraIntrinsics(fx=620.0, fy=620.0, cx=320.0, cy=240.0, width=640, height=480)
    pose = UAVPose(lat=CHENNAI_LAT, lon=CHENNAI_LON, alt_m=100.0, yaw_deg=42.0, pitch_deg=-65.0, roll_deg=4.0)
    lat, lon = pixel_to_latlon(250.0, 190.0, intr, pose)
    u, v = project_latlon_to_pixel(lat, lon, intr, pose)
    assert abs(u - 250.0) < 1e-4
    assert abs(v - 190.0) < 1e-4

    # Check full synthetic georef evaluation set passes <= 10 m
    s = get_settings()
    cases = json.loads((s.sample_dir / "georef_eval.json").read_text())["cases"]
    errors = []
    for c in cases:
        p = UAVPose(**c["pose"])
        ci = CameraIntrinsics(**c["intrinsics"])
        pl, plo = pixel_to_latlon(c["pixel"][0], c["pixel"][1], ci, p)
        errors.append(haversine_m(pl, plo, c["gt_lat"], c["gt_lon"]))
    assert sum(errors) / len(errors) <= 10.0

    det = georeference_detection({"class": "person", "bbox": [300, 220, 340, 260]}, intr, pose)
    assert "lat" in det and "lon" in det


def test_chennai_default_and_navic_positioning(tmp_path):
    off = resolve_positioning()
    assert off.lat == CHENNAI_LAT and off.lon == CHENNAI_LON
    assert off.navic_live is False
    assert off.within_chennai_aoi is True
    assert "Offline positioning" in off.label

    adyar = resolve_positioning(target_lat=13.0012, target_lon=80.2565, location_name="Adyar Sector")
    assert adyar.within_chennai_aoi is True and adyar.navic_live is False

    # Reject coordinates outside Chennai AOI
    with pytest.raises(ValueError):
        resolve_positioning(target_lat=28.6139, target_lon=77.2090, location_name="Delhi")

    # Reject GPS ($GPGGA) while accepting genuine NavIC ($GIGGA) inside Chennai
    gps_nmea = tmp_path / "gps_only.nmea"
    gps_nmea.write_text("$GPGGA,092750.000,1304.9620,N,08016.2420,E,1,08,1.0,15.0,M,,,,*47\n")
    assert parse_navic_nmea_file(gps_nmea) is None

    # Talker ID $GIGGA alone without constellation/receiver provenance must not be accepted
    bare_nmea = tmp_path / "bare_gi.nmea"
    bare_nmea.write_text("$GIGGA,092750.000,1304.9620,N,08016.2420,E,1,08,1.0,15.0,M,,,,*22\n")
    assert parse_navic_nmea_file(bare_nmea) is None

    # Checksum-valid NavIC $GIGGA + $GIGSV (>=4 sats) is accepted
    navic_nmea = tmp_path / "navic.nmea"
    gsv_body = "GIGSV,1,1,06,01,45,120,42,02,52,210,44,03,38,300,39,04,61,045,46"
    ck = 0
    for ch in gsv_body:
        ck ^= ord(ch)
    navic_nmea.write_text(
        f"$GIGGA,092750.000,1304.9620,N,08016.2420,E,1,08,1.0,15.0,M,,,,*22\n"
        f"${gsv_body}*{ck:02X}\n"
    )
    live = resolve_positioning(navic_feed_path=str(navic_nmea))
    assert live.navic_live is True
    assert live.source == "navic_nmea"
    assert abs(live.lat - 13.0827) < 1e-3
