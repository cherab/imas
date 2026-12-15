"""Load a Raysect spectrometer scene from the IMAS optical spectrometer schema."""

from __future__ import annotations

from collections.abc import Mapping
from os import PathLike
from typing import Literal, overload

from raysect.core.scenegraph._nodebase import _NodeBase
from raysect.optical.material import Material

from ..._dbentry import _open_dbentry_for_reading
from ...ids.spectrometer import load_spectrometer_data
from ._model import Spectrometer, SpectrometerChannel

__all__ = ["load_spectrometer", "Spectrometer", "SpectrometerChannel"]


@overload
def load_spectrometer(
    backend_id: int,
    db_name: str,
    pulse: int,
    run: int,
    user_name: str | None = None,
    data_version: str | None = None,
    *,
    shot: int | None = None,
    dd_version: str | None = None,
    xml_path: str | PathLike[str] | None = None,
    ids_name: str = "spectrometer_visible",
    occurrence: int = 0,
    parent: _NodeBase | None = None,
    receiver: Literal["auto", "fibre_bundle", "detector"] = "auto",
    incident_refractive_index: float = 1.0,
    materials: Mapping[str, Material] | None = None,
    housing: bool = True,
) -> Spectrometer: ...


@overload
def load_spectrometer(
    uri: str | PathLike[str],
    mode: Literal["r"] | None = None,
    *,
    dd_version: str | None = None,
    xml_path: str | PathLike[str] | None = None,
    ids_name: str = "spectrometer_visible",
    occurrence: int = 0,
    parent: _NodeBase | None = None,
    receiver: Literal["auto", "fibre_bundle", "detector"] = "auto",
    incident_refractive_index: float = 1.0,
    materials: Mapping[str, Material] | None = None,
    housing: bool = True,
) -> Spectrometer: ...


def load_spectrometer(
    *args: object,
    ids_name: str = "spectrometer_visible",
    occurrence: int = 0,
    parent: _NodeBase | None = None,
    receiver: Literal["auto", "fibre_bundle", "detector"] = "auto",
    incident_refractive_index: float = 1.0,
    materials: Mapping[str, Material] | None = None,
    housing: bool = True,
    **kwargs: object,
) -> Spectrometer:
    """Load optical components and fibre observers into a Raysect scene.

    The model uses the static optical geometry of the selected IDS occurrence.

    Parameters
    ----------
    *args
        IMAS URI, NetCDF path, or legacy query arguments for `~imas.db_entry.DBEntry`.
    ids_name
        Name of the IDS implementing the optical spectrometer channel schema.
    occurrence
        IDS occurrence to load.
    parent
        Optional parent in whose frame the IDS positions and directions are given.
    receiver
        Select the fibre bundle explicitly if both a detector and a fibre bundle
        are present. Only fibre bundles currently have an observer model.
    incident_refractive_index
        Refractive index of the incident medium, used with the IDS numerical aperture.
    materials
        Raysect material overrides keyed by optical element name or indexed IDS path.
        The indexed path takes precedence if both match.
    housing
        Add an absorbing housing fitted to the optical train. The first aperture of each
        channel defines an opening along its IDS X3 axis. If the IDS has no apertures, open
        the walls in the nominal exit directions with clearance around the final optics.
    **kwargs
        Keyword arguments for opening an IMAS entry, such as ``uri`` or legacy query parameters.
        URIs and NetCDF paths are opened in read mode automatically.

    Returns
    -------
    Spectrometer
        Spectrometer node with an optional housing. Index it by channel number or name
        to access the channel's fibre observers and optical primitives.

    Examples
    --------
    Load a spectrometer into a Raysect world.

    >>> from raysect.core import Point3D
    >>> from raysect.optical import World
    >>> from cherab.imas.observer import load_spectrometer
    >>> world = World()
    >>> spectrometer = load_spectrometer(
    ...     "imas:hdf5?path=/path/to/db/spectrometer/",
    ...     receiver="fibre_bundle",
    ...     parent=world,
    ... )
    >>> housing = spectrometer.housing

    Select the first channel and find the centre of its first fibre in world coordinates.

    >>> channel = spectrometer[0]
    >>> fibre = channel.fibre_optics[0]
    >>> centre = Point3D(0, 0, 0).transform(fibre.to_root())
    >>> element_names = [element.name for element in channel.optical_elements]
    """
    with _open_dbentry_for_reading(*args, **kwargs) as entry:
        data = load_spectrometer_data(entry.get(ids_name, occurrence=occurrence))
    return Spectrometer(
        data,
        parent=parent,
        receiver=receiver,
        incident_refractive_index=incident_refractive_index,
        materials=materials,
        housing=housing,
    )
