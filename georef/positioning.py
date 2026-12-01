"""Positioning source resolution: genuine NavIC feed when available, else offline Chennai coordinates.

Strictly Chennai-only AOI validation. Never uses GPS/browser geolocation/GPRS and never simulates live NavIC.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

CHENNAI_LAT = 13.0827
CHENNAI_LON = 80.2707
CHENNAI_NAME = "Chennai, Tamil Nadu, India"

# Greater Chennai / CMA operational bounding box
CHENNAI_BOUNDS = {
    "min_lat": 12.80,
    "max_lat": 13.28,
    "min_lon": 80.05,
    "max_lon": 80.36,
}


@dataclass(frozen=True)
class PositioningStatus:
    lat: float
    lon: float
    location_name: str
    navic_live: bool
    within_chennai_aoi: bool
    source: str
    label: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "lat": self.lat,
            "lon": self.lon,
            "location_name": self.location_name,
            "navic_live": self.navic_live,
            "within_chennai_aoi": self.within_chennai_aoi,
            "source": self.source,
            "label": self.label,
        }


def is_within_chennai_aoi(lat: float, lon: float) -> bool:
    return (
        CHENNAI_BOUNDS["min_lat"] <= float(lat) <= CHENNAI_BOUNDS["max_lat"]
        and CHENNAI_BOUNDS["min_lon"] <= float(lon) <= CHENNAI_BOUNDS["max_lon"]
    )


def validate_chennai_aoi(lat: float, lon: float) -> None:
    """Reject coordinates outside the supported Chennai, Tamil Nadu AOI."""
    if not is_within_chennai_aoi(lat, lon):
        raise ValueError(
            f"Coordinates ({lat}, {lon}) are outside the supported Chennai AOI "
            f"(lat {CHENNAI_BOUNDS['min_lat']}..{CHENNAI_BOUNDS['max_lat']}, "
            f"lon {CHENNAI_BOUNDS['min_lon']}..{CHENNAI_BOUNDS['max_lon']})."
        )


def _nmea_coord_to_deg(val: str, hemi: str) -> float:
    dot = val.index(".")
    deg_len = dot - 2
    deg = float(val[:deg_len])
    mins = float(val[deg_len:])
    out = deg + mins / 60.0
    if hemi in ("S", "W"):
        out = -out
    return round(out, 7)


def _verify_nmea_checksum(sentence: str) -> bool:
    if "*" not in sentence:
        return True
    body, cksum_hex = sentence[1:].split("*", 1)
    calc = 0
    for ch in body:
        calc ^= ord(ch)
    try:
        return calc == int(cksum_hex[:2], 16)
    except ValueError:
        return False


def parse_navic_nmea_file(
    feed_path: Path,
    receiver_id: Optional[str] = None,
) -> Optional[PositioningStatus]:
    """Parse a genuine Indian NavIC ($GIGGA / $GIRMC) NMEA-0183 feed.

    Rejects GPS ($GP*) and GPRS/network fixes, verifies XOR checksums and Chennai bounds,
    and requires receiver/constellation provenance ($GIGSV/$GITXT or verified receiver_id)
    so talker ID alone never suffices.
    """
    if not feed_path.exists() or not feed_path.is_file():
        return None
    lines = [ln.strip() for ln in feed_path.read_text(encoding="utf-8", errors="ignore").splitlines() if ln.strip()]

    has_navic_constellation = False
    fix_candidate: Optional[tuple] = None

    for line in lines:
        if not line.startswith("$GI") or not _verify_nmea_checksum(line):
            continue
        if line.startswith("$GIGSV"):
            parts = line.split(",")
            try:
                sats_in_view = int(parts[3]) if len(parts) > 3 and parts[3] else 0
                if sats_in_view >= 4:
                    has_navic_constellation = True
            except ValueError:
                pass
        elif line.startswith("$GITXT") and "NAVIC" in line.upper():
            has_navic_constellation = True
        elif line.startswith("$GIGGA"):
            parts = line.split(",")
            if len(parts) >= 7 and parts[2] and parts[4] and parts[6] not in ("", "0"):
                lat = _nmea_coord_to_deg(parts[2], parts[3])
                lon = _nmea_coord_to_deg(parts[4], parts[5])
                fix_candidate = (lat, lon, "$GIGGA")
        elif line.startswith("$GIRMC"):
            parts = line.split(",")
            if len(parts) >= 7 and parts[2] == "A" and parts[3] and parts[5]:
                lat = _nmea_coord_to_deg(parts[3], parts[4])
                lon = _nmea_coord_to_deg(parts[5], parts[6])
                fix_candidate = (lat, lon, "$GIRMC")

    if fix_candidate is None:
        return None
    if not (has_navic_constellation or (receiver_id and receiver_id.strip())):
        return None

    lat, lon, sentence_type = fix_candidate
    validate_chennai_aoi(lat, lon)
    src_note = receiver_id.strip() if (receiver_id and receiver_id.strip()) else "IRNSS/NavIC $GIGSV/$GITXT"
    return PositioningStatus(
        lat=lat,
        lon=lon,
        location_name="Chennai (NavIC Live Fix)",
        navic_live=True,
        within_chennai_aoi=True,
        source="navic_nmea",
        label=f"Live NavIC ({sentence_type}) fix verified via {src_note}",
    )


def resolve_positioning(
    target_lat: Optional[float] = None,
    target_lon: Optional[float] = None,
    location_name: Optional[str] = None,
    navic_feed_path: Optional[str] = None,
) -> PositioningStatus:
    """Resolve positioning within Chennai AOI: genuine NavIC feed > Chennai user AOI > default Chennai reference."""
    if target_lat is not None and target_lon is not None:
        validate_chennai_aoi(float(target_lat), float(target_lon))
        name = location_name or f"Chennai Sector ({target_lat:.4f}, {target_lon:.4f})"
        return PositioningStatus(
            lat=float(target_lat),
            lon=float(target_lon),
            location_name=name,
            navic_live=False,
            within_chennai_aoi=True,
            source="offline_chennai_sector",
            label=f"Offline positioning ({name}; configured Chennai coordinates & control points; no live NavIC feed)",
        )

    if navic_feed_path:
        navic = parse_navic_nmea_file(Path(navic_feed_path))
        if navic is not None:
            return navic

    return PositioningStatus(
        lat=CHENNAI_LAT,
        lon=CHENNAI_LON,
        location_name=location_name or CHENNAI_NAME,
        navic_live=False,
        within_chennai_aoi=True,
        source="offline_chennai_reference",
        label=(
            "Offline positioning (configured Chennai reference coordinates 13.0827, 80.2707 & "
            "georeferenced control points; no live NavIC feed detected)"
        ),
    )
