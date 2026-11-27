#!/usr/bin/env python3
"""Build Astra's clean astronomical morphology atlas.

RGB is a deliberately low/mid-frequency Milky Way dust layer. Alpha is not
transparency: it stores a sparse H-alpha emission-morphology mask. Runtime WGSL
reconstructs scene-linear emission color from that scalar mask, so survey
photometry guides the shapes without importing photographic color or stars.

The H-alpha source is the Galactic Cartesian Finkbeiner composite. The NASA SVS
Milky Way source used by Astra is equatorial plate carrée, so the scalar field
is reprojected with the standard IAU J2000 equatorial-to-Galactic rotation.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import (
    gaussian_filter,
    gaussian_filter1d,
    map_coordinates,
    median_filter,
)


EQ_TO_GAL = np.array([
    [-0.0548755604162154, -0.8734370902348850, -0.4838350155487132],
    [0.4941094278755837, -0.4448296299600112, 0.7469822444972189],
    [-0.8676661490190047, -0.1980763734312015, 0.4559837761750669],
], dtype=np.float64)


def smoothstep(lo: float, hi: float, value: np.ndarray) -> np.ndarray:
    t = np.clip((value - lo) / (hi - lo), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def regularize_spherical_base(base: np.ndarray) -> np.ndarray:
    """Keep coherent dust while making an equirectangular source pole-safe."""
    linear = (base.astype(np.float32) / 255.0) ** 2.2
    linear = gaussian_filter(
        linear, sigma=(1.25, 1.25, 0.0),
        mode=("nearest", "wrap", "nearest"),
    )

    # The scene supplies its own stars. Remove the faint diffuse floor so only
    # coherent Milky Way dust survives outside the bright band.
    linear = np.maximum(linear - 0.0045, 0.0)
    luminance = np.einsum(
        "hwc,c->hw", linear,
        np.array([0.2126, 0.7152, 0.0722], dtype=np.float32),
    )
    linear *= smoothstep(0.0015, 0.012, luminance)[:, :, None]

    height, _, _ = linear.shape
    for row in range(height):
        latitude = np.pi / 2.0 - np.pi * (row + 0.5) / height
        cosine = max(np.cos(latitude), 0.015)
        # A constant angular footprint requires a wider longitudinal filter as
        # plate-carrée texels converge toward a pole.
        sigma_longitude = min(1.25 / cosine, 96.0)
        linear[row] = gaussian_filter1d(
            linear[row], sigma=sigma_longitude,
            axis=0, mode="wrap",
        )
        # The final cap must have one longitude-independent limit. Fading only
        # diffuse RGB leaves Astra's procedural point sources unaffected.
        pole_fade = smoothstep(
            np.deg2rad(80.0), np.deg2rad(89.5), abs(latitude),
        )
        linear[row] *= 1.0 - pole_fade

    return np.round(
        np.clip(linear, 0.0, 1.0) ** (1.0 / 2.2) * 255.0,
    ).astype(np.uint8)


def fits_data_offset(path: Path) -> tuple[int, int, int]:
    """Return byte offset, width, height for a simple two-dimensional FITS."""
    header = b""
    with path.open("rb") as stream:
        while True:
            block = stream.read(2880)
            if len(block) != 2880:
                raise ValueError(f"{path}: truncated FITS header")
            header += block
            cards = [block[i:i + 80] for i in range(0, 2880, 80)]
            if any(card.startswith(b"END ") for card in cards):
                break

    values: dict[str, str] = {}
    for i in range(0, len(header), 80):
        card = header[i:i + 80].decode("ascii", errors="replace")
        if len(card) >= 10 and card[8] == "=":
            values[card[:8].strip()] = card[10:].split("/", 1)[0].strip()
    if int(values["BITPIX"]) != -32 or int(values["NAXIS"]) != 2:
        raise ValueError(f"{path}: expected a 2-D float32 FITS image")
    return len(header), int(values["NAXIS1"]), int(values["NAXIS2"])


def reproject_halpha(path: Path, width: int, height: int) -> np.ndarray:
    offset, source_width, source_height = fits_data_offset(path)
    source = np.memmap(
        path, dtype=">f4", mode="r", offset=offset,
        shape=(source_height, source_width),
    )
    output = np.empty((height, width), dtype=np.float32)

    # The output convention matches sky.ts:
    # u = .5 - right-ascension / 2pi, v = .5 - declination / pi.
    right_ascension = (
        np.pi - 2.0 * np.pi * (np.arange(width, dtype=np.float64) + 0.5) / width
    )
    cos_ra = np.cos(right_ascension)
    sin_ra = np.sin(right_ascension)

    for first_row in range(0, height, 128):
        last_row = min(first_row + 128, height)
        declination = (
            np.pi / 2.0
            - np.pi * (np.arange(first_row, last_row, dtype=np.float64) + 0.5)
            / height
        )
        cos_dec = np.cos(declination)[:, None]
        sin_dec = np.sin(declination)[:, None]

        # Standard astronomical Cartesian ordering is
        # (cos(dec)cos(ra), cos(dec)sin(ra), sin(dec)).
        equatorial = np.stack(np.broadcast_arrays(
            cos_dec * cos_ra[None, :],
            cos_dec * sin_ra[None, :],
            sin_dec,
        ), axis=0)
        galactic = np.einsum("ij,jhw->ihw", EQ_TO_GAL, equatorial)
        longitude = np.arctan2(galactic[1], galactic[0])
        latitude = np.arcsin(np.clip(galactic[2], -1.0, 1.0))

        # FITS WCS: GLON decreases from +180 to -180 with x; row zero is south.
        source_x = source_width * (0.5 - longitude / (2.0 * np.pi)) - 0.5
        source_y = source_height * (0.5 + latitude / np.pi) - 0.5
        source_x %= source_width
        output[first_row:last_row] = map_coordinates(
            source, [source_y, source_x],
            order=1, mode="grid-wrap", prefilter=False,
        )

    output = np.where(
        np.isfinite(output) & (output >= 0.0) & (output < 1.0e5),
        output, 0.0,
    )
    return output


def extract_emission_morphology(rayleighs: np.ndarray) -> np.ndarray:
    """Extract sparse complexes, shells and filaments instead of diffuse haze."""
    # Remove isolated compact residuals before nonlinear contrast expansion.
    clean = median_filter(rayleighs, size=3, mode="nearest")
    log_radiance = np.log1p(clean / 0.2) / np.log1p(160.0 / 0.2)
    log_radiance = np.clip(log_radiance, 0.0, 1.0)

    coherent = gaussian_filter(
        log_radiance, sigma=1.25, mode=("nearest", "wrap"),
    )
    broad = gaussian_filter(
        coherent, sigma=(24.0, 48.0), mode=("nearest", "wrap"),
    )
    local_excess = np.maximum(coherent - broad, 0.0)

    # Very bright regions supply bodies/knots. The locally normalized term
    # keeps large shells and filament networks without turning the Galactic
    # plane into one continuous luminous strip.
    bodies = smoothstep(0.55, 0.93, coherent)
    filaments = (
        smoothstep(0.012, 0.105, local_excess)
        * smoothstep(0.17, 0.58, coherent)
    )
    dy, dx = np.gradient(coherent)
    boundary_strength = gaussian_filter(
        np.hypot(dx, dy), sigma=1.0, mode=("nearest", "wrap"),
    )
    boundaries = (
        smoothstep(0.0025, 0.025, boundary_strength)
        * smoothstep(0.18, 0.62, coherent)
    )

    morphology = np.clip(
        0.42 * bodies + 0.72 * filaments + 0.20 * boundaries,
        0.0, 1.0,
    )
    # A soft floor makes most of the sphere exactly empty while retaining
    # translucent outer shells around the selected complexes.
    morphology = smoothstep(0.025, 0.78, morphology)
    return morphology.astype(np.float32)


def direction(longitude_deg: float, latitude_deg: float) -> np.ndarray:
    longitude = np.deg2rad(longitude_deg)
    latitude = np.deg2rad(latitude_deg)
    return np.array([
        np.cos(latitude) * np.cos(longitude),
        np.cos(latitude) * np.sin(longitude),
        np.sin(latitude),
    ], dtype=np.float64)


def tangent_frame(center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    longitude = np.arctan2(center[1], center[0])
    latitude = np.arcsin(np.clip(center[2], -1.0, 1.0))
    east = np.array([-np.sin(longitude), np.cos(longitude), 0.0])
    north = np.array([
        -np.sin(latitude) * np.cos(longitude),
        -np.sin(latitude) * np.sin(longitude),
        np.cos(latitude),
    ])
    return east, north


def curate_emission_clusters(morphology: np.ndarray) -> np.ndarray:
    """Relocate three real complexes into a deliberate all-sky composition.

    The source survey naturally concentrates H-alpha along the Galactic plane.
    Keeping that layout produced one continuous belt. Each entry below selects
    a structurally rich real complex in Galactic coordinates, then rotates it
    to an independent equatorial target with its own radius, roll and scale.
    """
    # source (l, b), target (RA, Dec), radius, roll, scale, strength
    clusters = [
        ((205.0, -15.0), (32.0, 44.0), 27.0, 18.0, 0.92, 0.88),
        ((258.0, -4.0), (158.0, -38.0), 24.0, -34.0, 1.04, 0.78),
        ((80.0, 0.0), (282.0, 24.0), 21.0, 61.0, 0.86, 1.00),
    ]
    height, width = morphology.shape
    output = np.zeros_like(morphology)
    right_ascension = (
        np.pi - 2.0 * np.pi * (np.arange(width, dtype=np.float64) + 0.5) / width
    )
    cos_ra = np.cos(right_ascension)
    sin_ra = np.sin(right_ascension)

    prepared = []
    for source_gal, target_eq, radius_deg, roll_deg, scale, strength in clusters:
        source_center = EQ_TO_GAL.T @ direction(*source_gal)
        source_east, source_north = tangent_frame(source_center)
        target_center = direction(*target_eq)
        target_east, target_north = tangent_frame(target_center)
        prepared.append((
            source_center, source_east, source_north,
            target_center, target_east, target_north,
            np.deg2rad(radius_deg), np.deg2rad(roll_deg), scale, strength,
        ))

    for first_row in range(0, height, 128):
        last_row = min(first_row + 128, height)
        declination = (
            np.pi / 2.0
            - np.pi * (np.arange(first_row, last_row, dtype=np.float64) + 0.5)
            / height
        )
        cos_dec = np.cos(declination)[:, None]
        sin_dec = np.sin(declination)[:, None]
        view = np.stack(np.broadcast_arrays(
            cos_dec * cos_ra[None, :],
            cos_dec * sin_ra[None, :],
            sin_dec,
        ), axis=0)
        selected = np.zeros((last_row - first_row, width), dtype=np.float32)

        for (
            source_center, source_east, source_north,
            target_center, target_east, target_north,
            radius, roll, scale, strength,
        ) in prepared:
            local_x = np.einsum("i,ihw->hw", target_east, view)
            local_y = np.einsum("i,ihw->hw", target_north, view)
            local_z = np.clip(
                np.einsum("i,ihw->hw", target_center, view), -1.0, 1.0,
            )
            angular_distance = np.arccos(local_z)
            radial_sine = np.hypot(local_x, local_y)
            inverse_radial_sine = np.divide(
                1.0, radial_sine,
                out=np.zeros_like(radial_sine),
                where=radial_sine > 1.0e-12,
            )
            unit_x = local_x * inverse_radial_sine
            unit_y = local_y * inverse_radial_sine
            cos_roll = np.cos(roll)
            sin_roll = np.sin(roll)
            rolled_x = cos_roll * unit_x - sin_roll * unit_y
            rolled_y = sin_roll * unit_x + cos_roll * unit_y
            source_distance = angular_distance * scale
            source_direction = (
                source_center[:, None, None] * np.cos(source_distance)
                + source_east[:, None, None]
                * (np.sin(source_distance) * rolled_x)
                + source_north[:, None, None]
                * (np.sin(source_distance) * rolled_y)
            )
            source_ra = np.arctan2(source_direction[1], source_direction[0])
            source_dec = np.arcsin(np.clip(source_direction[2], -1.0, 1.0))
            source_x = width * (0.5 - source_ra / (2.0 * np.pi)) - 0.5
            source_y = height * (0.5 - source_dec / np.pi) - 0.5
            source_x %= width
            source_y = np.clip(source_y, 0.0, height - 1.0)
            sampled = map_coordinates(
                morphology, [source_y, source_x],
                order=1, mode="nearest", prefilter=False,
            )
            envelope = 1.0 - smoothstep(radius * 0.64, radius, angular_distance)
            selected = np.maximum(
                selected, sampled * envelope.astype(np.float32) * strength,
            )

        output[first_row:last_row] = selected

    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--halpha", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mask-preview", type=Path)
    args = parser.parse_args()

    base = np.asarray(Image.open(args.base).convert("RGB"), dtype=np.uint8)
    base = regularize_spherical_base(base)
    height, width, _ = base.shape
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.halpha:
        halpha = reproject_halpha(args.halpha, width, height)
        morphology = extract_emission_morphology(halpha)
        morphology = curate_emission_clusters(morphology)
        rgba = np.empty((height, width, 4), dtype=np.uint8)
        rgba[:, :, :3] = base
        rgba[:, :, 3] = np.round(morphology * 255.0).astype(np.uint8)
        Image.fromarray(rgba, "RGBA").save(
            args.output, optimize=True, compress_level=9,
        )
        if args.mask_preview:
            args.mask_preview.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba[:, :, 3], "L").save(
                args.mask_preview, optimize=True, compress_level=9,
            )
        percentiles = np.percentile(
            morphology, [0, 50, 75, 90, 95, 97, 99, 100],
        )
        detail = f"; emission percentiles {percentiles.tolist()}"
    else:
        Image.fromarray(base, "RGB").save(
            args.output, optimize=True, compress_level=9,
        )
        detail = "; diffuse RGB only"
    print(f"wrote {args.output} ({width}x{height}){detail}")


if __name__ == "__main__":
    main()
