# Spectrometer geometry

Use `cherab.imas.ids.spectrometer.load_spectrometer_data` with an IDS that implements the optical spectrometer channel schema.
The schema describes the receivers, apertures and optical elements and can be used for visible or infrared wavelengths.
For files written with a custom DD, pass the matching XML file to `DBEntry`.

```python
from imas import DBEntry

from cherab.imas.ids.spectrometer import load_spectrometer_data

with DBEntry(
    "spectrometer_visible.nc", "r", xml_path="data/custom_dd/spectrometer_visible.xml"
) as entry:
    ids = entry.get("spectrometer_visible")

data = load_spectrometer_data(ids)
channel = data.channels[0]
receiver = channel.select_receiver()  # Explicit selection if both receivers exist.
optical_elements = channel.optical_elements
```

Lengths and material wavelengths use metres.
The reader converts cylindrical `(r, phi, z)` coordinates with `phi` in radians to global Cartesian coordinates.
`geometry.centre` retains the IDS reference point.

## Component selection and missing values

| Input                                          | Reader behavior                                                                                                                       |
| ---------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- |
| Detector and fibre bundle                      | Retain both when populated. Use `select_receiver("detector")` or `select_receiver("fibre_bundle")` to select the observation surface. |
| Neither receiver present                       | Raise a `ValueError` with the channel path.                                                                                           |
| Apertures and optical elements                 | Retain every entry in IDS order, including diaphragms alongside apertures.                                                            |
| Optional material properties                   | Return `None` if absent.                                                                                                              |
| Missing geometry type or other required fields | Raise a `ValueError` with the field path.                                                                                             |
| Unknown identifier                             | Raise a `NotImplementedError`.                                                                                                        |
| Missing channel name                           | Assign `channel-{index}`.                                                                                                             |
| Static geometry without time data              | Read the supplied geometry and retain measurement validity as metadata.                                                               |

Empty IDS primitives are detected using `has_value`, not truthiness of their
numeric value. Required values reject non-finite numbers and IMAS sentinels;
arrays also reject embedded sentinels. Legitimate zeros in positions and vector
components are accepted. The reader leaves the input IDS unchanged during extraction.
Tables read directly from the IDS retain their dtype and share storage with the loaded field, so copy a table before modifying it independently.

## Local frames

The reader takes all three axes from the custom DD geometry and assumes they form a left-handed orthogonal basis.

`Geometry` stores a right-handed unit basis for Raysect and CHERAB model construction.
Its axes are `Vector3D` values and its origin is a `Point3D`.
Use `geometry.transform` to place a local point or primitive in the scene.

```text
local x = -normalize(X1)
local y = normalize(X2)
local z = normalize(X3)
```

It maps outline coordinates `(u, v)` to `(-u, v)` and uses the supplied X3 to orient the outline.
For fibre core centres, the same coordinate mapping followed by `geometry.transform` returns global `Point3D` values.
The IDS width and curvature fields retain their axis names and signs.
The local X and Y widths come from `x1_width` and `x2_width`, respectively.

`Geometry.outline` holds counter-clockwise Raysect `Point3D` vertices in the local XY plane with `z=0`.
The reader assumes a valid IDS outline with the first vertex repeated at the end.
The closing edge is implicit.
Use `point.transform(geometry.transform)` to place a vertex in global coordinates.
`Geometry.surface` gives the projected area calculated from the dimensions or outline.
`Geometry.reported_surface` preserves the optional IDS `surface` value in square metres.

## Optical geometry and materials

The reader supports the five standard plane, cylinder, sphere and torus identifiers and the DIM dictionary's elliptical, hyperbolic, parabolic and even-asphere prescriptions.
Conic foci are returned in global Cartesian metres.
For an even asphere, the vertex is at `geometry.centre`, the signed vertex radius is in metres, and the conic constant is dimensionless.
The coefficients multiply successive even powers starting at four of the radius normalised by one metre.
The opening retains its original local coordinates relative to the vertex.
For a circular aperture, the projected area excludes any concentric bore specified by `inner_radius`.

The reader retains element names, material type names and descriptions, including materials without spectral tables.
For fibres it retains the optional numerical aperture, equal to the incident refractive index times the sine of the acceptance half-angle.

Populated material tables require their type and wavelength axis. Metals require
the refractive index and extinction coefficient; dielectrics require the
refractive index and transmission coefficient. Optional roughness remains absent
when unspecified. The reader assumes that populated property arrays match the length of their wavelength axis.
Material wavelengths must be positive and strictly increasing.

Scene construction still needs explicit treatment of the lens placement reference
and curvature sign convention, the reference path for transmission coefficients,
the mapping of material roughness, and fibre acceptance angles. These quantities
are not guessed by the data curation layer. Receiver validation also does not yet
check individual fibre overlap or containment inside the bundle outline.

Definitions: [spectrometer_visible IDS](https://imas-data-dictionary.readthedocs.io/en/latest/generated/ids/spectrometer_visible.html),
[optical element types](https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/optical_element_identifier.html),
[curvature types](https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/curved_object_curvature_identifier.html).

```{eval-rst}
.. autosummary::
   :toctree: _api/
   :recursive:
   :template: module.rst

   cherab.imas.ids.spectrometer
```
