"""Plot a spectrometer's optical surfaces and fibre ray paths from an IMAS entry."""

from __future__ import annotations

from argparse import ArgumentParser
from collections import Counter
from collections.abc import Iterator
from math import cos, hypot, sin, tau
from pathlib import Path
from typing import Literal, cast

import numpy as np
import plotly.graph_objects as go
from imas import DBEntry
from plotly.colors import qualitative
from raysect.core import Point3D, Primitive, Ray, Vector3D
from raysect.core.math import AffineMatrix3D
from raysect.core.math.random import seed
from raysect.optical import World
from raysect.optical.loggingray import LoggingRay

from cherab.imas.ids.optics import Geometry, OpticalElementType
from cherab.imas.ids.spectrometer import SpectrometerData, load_spectrometer_data
from cherab.imas.observer.spectrometer import Spectrometer

_ORIGIN = Point3D(0, 0, 0)
_COLORS = {
    OpticalElementType.MIRROR: "#406493",
    OpticalElementType.LENS: "#299a9a",
    OpticalElementType.DIAPHRAGM: "#676777",
}


def _coordinates(points: list[Point3D | None]) -> dict[str, list[float | None]]:
    return {
        axis: [getattr(point, axis) if point is not None else None for point in points]
        for axis in ("x", "y", "z")
    }


def _circle(radius: float) -> list[Point3D]:
    return [
        Point3D(radius * cos(tau * index / 64), radius * sin(tau * index / 64), 0)
        for index in range(64)
    ]


def _outline(geometry: Geometry) -> list[Point3D]:
    if geometry.outline is not None:
        return geometry.outline
    if geometry.radius is not None:
        return _circle(geometry.radius)
    if geometry.x1_width is None or geometry.x2_width is None:
        raise ValueError(f"{geometry.path}: incomplete aperture.")
    x, y = geometry.x1_width / 2, geometry.x2_width / 2
    return [Point3D(-x, -y, 0), Point3D(x, -y, 0), Point3D(x, y, 0), Point3D(-x, y, 0)]


def _surface_mesh(
    primitive: Primitive,
    frame: AffineMatrix3D,
    outline: list[Point3D],
    samples: int,
    color: str,
    *,
    front: bool = True,
) -> go.Mesh3d | go.Scatter3d:
    """Triangulate samples of the first surface hit in the element's axial direction.

    Returns
    -------
    go.Mesh3d or go.Scatter3d
        Sampled triangles, or individual intersections for a sparse projected face.
    """
    local = frame.inverse()
    bounds = [point.transform(local).z for point in primitive.bounding_box().vertices()]
    z = max(bounds) + 1e-6 if front else min(bounds) - 1e-6
    direction = Vector3D(0, 0, -1 if front else 1).transform(frame).normalise()
    xs = np.linspace(min(p.x for p in outline), max(p.x for p in outline), samples)
    ys = np.linspace(min(p.y for p in outline), max(p.y for p in outline), samples)
    vertices: list[Point3D | None] = []
    indices = np.full((samples, samples), -1)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            hit = primitive.hit(Ray(Point3D(x, y, z).transform(frame), direction))
            if hit is not None:
                indices[row, col] = len(vertices)
                vertices.append(hit.hit_point.transform(hit.primitive_to_world))

    triangles = []
    for row in range(samples - 1):
        for col in range(samples - 1):
            a, b = indices[row, col : col + 2]
            d, c = indices[row + 1, col : col + 2]
            triangles.extend(face for face in ((a, b, c), (a, c, d)) if min(face) >= 0)

    label = primitive.name if front else f"{primitive.name} (rear)"
    hover = "%{fullData.name}<br>%{x:.4f}, %{y:.4f}, %{z:.4f} m<extra></extra>"
    if not triangles:
        return go.Scatter3d(
            **_coordinates(vertices),
            mode="markers",
            marker={"size": 2, "color": color},
            name=label,
            legendgroup=primitive.name,
            showlegend=front,
            hovertemplate=hover,
        )
    i, j, k = zip(*triangles, strict=True)
    return go.Mesh3d(
        **_coordinates(vertices),
        i=i,
        j=j,
        k=k,
        name=label,
        legendgroup=primitive.name,
        showlegend=front,
        color=color,
        opacity=0.55,
        hovertemplate=hover,
    )


def _plot_geometry(
    fig: go.Figure, model: Spectrometer, data: SpectrometerData, surface_samples: int
) -> None:
    for channel, prescription in zip(model, data.channels, strict=True):
        frame = channel.to_root()
        for element, primitive in zip(
            prescription.optical_elements, channel.optical_elements, strict=True
        ):
            transform = frame * element.geometry.transform
            outline = _outline(element.geometry)
            color = _COLORS[element.type]
            fig.add_trace(_surface_mesh(primitive, transform, outline, surface_samples, color))
            if element.type == OpticalElementType.LENS:
                fig.add_trace(
                    _surface_mesh(
                        primitive, transform, outline, surface_samples, color, front=False
                    )
                )

        for index, aperture in enumerate(prescription.apertures):
            transform = frame * aperture.transform
            contours = [_outline(aperture)]
            if aperture.inner_radius:
                contours.append(_circle(aperture.inner_radius))
            for contour in contours:
                fig.add_trace(
                    go.Scatter3d(
                        **_coordinates([p.transform(transform) for p in [*contour, contour[0]]]),
                        name=f"{channel.name} aperture {index}",
                        mode="lines",
                        line={"width": 3, "color": "#77658a", "dash": "dash"},
                    )
                )
        fig.add_trace(
            go.Scatter3d(
                **_coordinates(
                    [_ORIGIN.transform(fibre.to_root()) for fibre in channel.fibre_optics.observers]
                ),
                mode="markers",
                marker={"size": 2, "color": "#283746"},
                name=f"{channel.name} fibre cores",
                text=[fibre.name for fibre in channel.fibre_optics.observers],
                hovertemplate="%{text}<extra></extra>",
            )
        )


def _ray_segments(
    ray: LoggingRay, fibre_name: str, launch: int
) -> Iterator[tuple[Point3D, Point3D, str]]:
    # A daughter ray may branch at a window. Draw each segment from its own origin.
    branch: list[str] = []
    for hit in ray.log:
        segment = cast(LoggingRay, hit.ray)
        depth = segment.depth
        del branch[depth:]
        start = branch[-1] if branch else fibre_name
        end = hit.primitive.name
        label = f"{start} → {end}<br>Launch {launch} · interaction {depth + 1}"
        branch.append(end)
        yield segment.origin, hit.hit_point.transform(hit.primitive_to_world), label


def _rz_ray_trace(
    segments: Iterator[tuple[Point3D, Point3D, str]], name: str, color: str
) -> go.Scatter:
    radius: list[float | None] = []
    height: list[float | None] = []
    labels: list[str] = []
    for start, end, label in segments:
        delta = start.vector_to(end)
        # R is nonlinear along a Cartesian ray. Sample its projected curve and
        # include the closest point to the Z axis when it lies within the segment.
        fractions = [i / 16 for i in range(17)]
        transverse = delta.x**2 + delta.y**2
        if transverse:
            closest = -(start.x * delta.x + start.y * delta.y) / transverse
            if 0 < closest < 1:
                fractions.append(closest)
                fractions.sort()
        radius.extend(hypot(start.x + f * delta.x, start.y + f * delta.y) for f in fractions)
        height.extend(start.z + f * delta.z for f in fractions)
        radius.append(None)
        height.append(None)
        labels.extend([label] * len(fractions))
        labels.append("")
    return go.Scatter(
        x=radius,
        y=height,
        mode="lines",
        line={"color": color, "width": 1.5},
        name=name,
        text=labels,
        hovertemplate="%{text}<br>R %{x:.4f} m · Z %{y:.4f} m<extra></extra>",
        opacity=0.65,
        visible=True,
    )


def _plot_rays(
    fig: go.Figure,
    model: Spectrometer,
    world: World,
    channel_index: int,
    fibre_indices: list[int],
    samples: int,
    max_depth: int,
    wavelength: float,
    *,
    projection: Literal["3d", "rz"],
) -> Counter[str]:
    counts: Counter[str] = Counter()
    channel = model[channel_index]
    template = LoggingRay(
        min_wavelength=wavelength - 0.5,
        max_wavelength=wavelength + 0.5,
        bins=1,
        extinction_prob=0,
        extinction_min_depth=1,
        max_depth=max_depth,
        importance_sampling=False,
    )
    for order, index in enumerate(fibre_indices):
        fibre = channel.fibre_optics.observers[index]
        transform = fibre.to_root()
        color = qualitative.Dark24[order % len(qualitative.Dark24)]
        vertices: list[Point3D | None] = []
        labels: list[str] = []
        # Use the observer's own disk and acceptance-cone sampling.
        for launch, (local_ray, _) in enumerate(fibre._generate_rays(template, samples), start=1):
            ray = template.copy(
                local_ray.origin.transform(transform),
                local_ray.direction.transform(transform).normalise(),
            )
            ray.trace(world)
            if not ray.log:
                continue
            counts.update({hit.primitive.name for hit in ray.log})
            segments = _ray_segments(ray, fibre.name, launch)
            if projection == "rz":
                fig.add_trace(_rz_ray_trace(segments, f"{fibre.name} · launch {launch}", color))
                continue
            for start, end, label in segments:
                vertices.extend((start, end, None))
                labels.extend((label, label, ""))
        if projection == "3d":
            fig.add_trace(
                go.Scatter3d(
                    **_coordinates(vertices),
                    mode="lines",
                    line={"color": color, "width": 2},
                    name=f"Rays from {fibre.name}",
                    text=labels,
                    hovertemplate="%{text}<extra></extra>",
                    opacity=0.62,
                )
            )
    return counts


def main() -> None:
    """Write a standalone interactive spectrometer view."""
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("entry", help="IMAS URI or NetCDF path.")
    parser.add_argument("--xml-path", type=Path, help="Custom data dictionary XML.")
    parser.add_argument("--occurrence", type=int, default=0)
    parser.add_argument("--projection", choices=("3d", "rz"), default="3d", help="View to plot.")
    parser.add_argument("--channel", type=int, default=0, help="Zero-based launch channel.")
    parser.add_argument("--fibre", type=int, nargs="+", help="Zero-based fibre indices.")
    parser.add_argument("--rays", type=int, default=48, help="Launch samples per selected fibre.")
    parser.add_argument("--surface-samples", type=int, default=33, help="Mesh samples per axis.")
    parser.add_argument("--max-depth", type=int, default=40, help="Maximum material interactions.")
    parser.add_argument("--wavelength", type=float, default=550, help="Wavelength in nanometres.")
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("spectrometer_view.html"))
    args = parser.parse_args()
    if args.rays < 0 or args.surface_samples < 3 or args.max_depth < 1:
        parser.error("--rays must be nonnegative, --surface-samples >= 3, and --max-depth >= 1.")
    if not np.isfinite(args.wavelength) or args.wavelength <= 0.5:
        parser.error("--wavelength must be finite and greater than 0.5 nm.")

    world = World()
    with DBEntry(args.entry, "r", xml_path=args.xml_path) as entry:
        data = load_spectrometer_data(entry.get("spectrometer_visible", occurrence=args.occurrence))
    model = Spectrometer(data, receiver="fibre_bundle", parent=world)
    if not 0 <= args.channel < len(model):
        parser.error("--channel is outside the available channels.")
    fibres = model[args.channel].fibre_optics.observers
    indices = (
        list(dict.fromkeys(args.fibre))
        if args.fibre
        else sorted({0, len(fibres) // 2, len(fibres) - 1})
    )
    if args.rays and any(not 0 <= index < len(fibres) for index in indices):
        parser.error("--fibre contains an index outside the selected channel.")

    fig = go.Figure()
    if args.projection == "3d":
        _plot_geometry(fig, model, data, args.surface_samples)
    if args.rays:
        seed(args.seed)
        counts = _plot_rays(
            fig,
            model,
            world,
            args.channel,
            indices,
            args.rays,
            args.max_depth,
            args.wavelength,
            projection=args.projection,
        )
        print(f"Traced {args.rays * len(indices)} rays. Rays hitting each component:")
        print(", ".join(f"{name} {count}" for name, count in counts.most_common()) or "No hits.")
    fig.update_layout(
        title={
            "text": f"{model[args.channel].name} · Spectrometer ray paths",
            "x": 0.02,
        },
        template="plotly_white",
    )
    if args.projection == "rz":
        fig.update_layout(
            xaxis={"title": "R (m)", "autorange": True},
            yaxis={"title": "Z (m)", "autorange": True},
            margin={"l": 65, "r": 15, "b": 55, "t": 105},
            legend={
                "title": "Fibre and launch",
                "itemclick": "toggle",
                "itemdoubleclick": "toggleothers",
            },
            updatemenus=[
                {
                    "type": "buttons",
                    "direction": "right",
                    "showactive": False,
                    "x": 1,
                    "y": 1.02,
                    "xanchor": "right",
                    "yanchor": "bottom",
                    "buttons": [
                        {"label": "Show all", "method": "restyle", "args": [{"visible": True}]},
                        {
                            "label": "Hide all",
                            "method": "restyle",
                            "args": [{"visible": "legendonly"}],
                        },
                    ],
                }
            ],
        )
    else:
        fig.update_layout(
            scene={
                "aspectmode": "data",
                "xaxis_title": "X (m)",
                "yaxis_title": "Y (m)",
                "zaxis_title": "Z (m)",
            },
            margin={"l": 0, "r": 0, "b": 0, "t": 55},
            legend={"groupclick": "togglegroup"},
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    fig.write_html(args.output, include_plotlyjs=True, full_html=True)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
