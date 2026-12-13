"""Circular bends drawn with tangents to the design arc."""

import gdsfactory as gf
import numpy as np


def _tangent_bend(
    xs: gf.CrossSection,
    radius: float | None,
    angle: float,
    *,
    steps: int,
    reference_radius: float,
) -> gf.Component:
    """Extrude an arc sampled at ``steps`` tangent intersections per reference quarter turn."""
    if radius is None:
        radius = xs.radius
    if radius is None or not np.isfinite(radius) or radius <= xs.width / 2:
        raise ValueError("Bend radius must exceed half the waveguide width")
    xs.validate_radius(radius)
    if not np.isfinite(angle) or not 0 < abs(angle) < 360:
        raise ValueError(
            "Bend angle must be finite and between 0 and 360 degrees in magnitude"
        )

    # The mask is a circumscribed polygon. Adjacent tangents meet halfway
    # between their contact angles, at a radius scaled by sec(half step).
    # Increase the count with sqrt(radius) to bound the radial error.
    sweep = np.deg2rad(abs(angle))
    count = int(np.ceil(steps * abs(angle) / 90 * np.sqrt(radius / reference_radius)))
    step = sweep / count
    mid = (np.arange(count) + 0.5) * step
    theta = np.r_[0, mid, sweep]
    radii = np.full_like(theta, radius / np.cos(step / 2))
    radii[[0, -1]] = radius
    path = gf.Path(
        np.column_stack(
            (
                radii * np.sin(theta),
                np.sign(angle) * (radius - radii * np.cos(theta)),
            )
        )
    )
    path.start_angle = 0
    path.end_angle = angle
    c = path.extrude(xs)
    xs.add_bbox(
        c,
        top=None if angle in (180, -180, -90) else 0,
        bottom=0 if angle == -90 else None,
    )
    # Optical length follows the design arc, independent of mask sampling.
    length = float(gf.snap.snap_to_grid(radius * sweep))
    c.info["length"] = length
    c.info["dy"] = float(abs(path.points[-1, 0]))
    c.info["radius"] = float(radius)
    c.info["width"] = xs.width
    c.add_route_info(
        cross_section=xs,
        length=length,
        n_bend_90=abs(angle / 90),
        min_bend_radius=radius,
    )
    for port in c.ports:
        port.info["radius"] = float(
            np.sign(angle) * radius * (-1 if port.name == "o1" else 1)
        )
    return c
