# Spectrometer

| IMAS IDS               | Data Dictionary (DD) version | Support            |
| ---------------------- | ---------------------------- | ------------------ |
| `spectrometer_visible` | v4.2.0 and later (assumed)   | Fibre observations |

The version assumes adoption of the [proposed optical fields](https://github.com/iterorganization/IMAS-Data-Dictionary/issues/322).
The DIM custom DD provides these fields, including `fibre_bundle.numerical_aperture` and the dimensionless `conic_constant` for even aspheres.

## Load a spectrometer and select a fibre

Use the IMAS URI for the entry containing your `spectrometer_visible` IDS.

```python
from raysect.optical import World

from cherab.imas.observer import load_spectrometer

world = World()
spectrometer = load_spectrometer(
    "imas:hdf5?path=/path/to/db/spectrometer/",
    receiver="fibre_bundle",
    parent=world,
)
channel = spectrometer[0]
fibre = channel.fibre_optics[0]
optical_elements = channel.optical_elements
```

See {py:func}`~cherab.imas.observer.load_spectrometer` for parameters and return values.

With an emitting plasma in the same world, configure the selected fibre's wavelength range and pipelines, then call `fibre.observe()`.

(spectrometer-scene-graph)=

## Raysect scene graph

Each arrow runs from parent to child.
The channel branch repeats for every channel and the housing is shared.

```{md-mermaid}
flowchart TD
    accDescr: The spectrometer owns the housing and channel nodes. Each channel owns its optical primitives and a group of fibre observers.
    W([World]) --> S("Spectrometer<br/>spectrometer")
    S --> H("Housing · optional<br/>spectrometer.housing")
    S --> C("SpectrometerChannel<br/>channel = spectrometer[i]")
    C --> G("FibreOpticGroup<br/>channel.fibre_optics")
    C --> P("Primitive<br/>channel.optical_elements[k]")
    G --> F("FibreOptic<br/>channel.fibre_optics[j]")
    classDef instrument fill:#3b82f6,fill-opacity:0.16,stroke:#3b82f6
    classDef geometry fill:#f97316,fill-opacity:0.16,stroke:#ea751c
    classDef observer fill:#14b8a6,fill-opacity:0.16,stroke:#0d9488
    class S,C instrument
    class H,P geometry
    class G,F observer
```

See {py:class}`~cherab.imas.observer.spectrometer.Spectrometer` and {py:class}`~cherab.imas.observer.spectrometer.SpectrometerChannel` for the properties of each node.

Set `spectrometer.transform` to move the whole instrument.
Changing `channel.transform` moves only that channel's fibres and optical elements.
The housing and its openings stay in place.

## For developers

### From IDS channels to scene objects

```{md-mermaid}
flowchart TD
    accDescr: The loader reads each channel into structured data and uses the bundle, optical elements and apertures to build the scene.
    IDS["spectrometer_visible<br/>channel[i]"] --> D("load_spectrometer_data<br/>SpectrometerData.channels[i]")
    D --> B["fibre_bundle"]
    D --> E["optical_element"]
    D --> A["aperture"]
    B --> F("Fibre positions and NA<br/>FibreOpticGroup")
    E --> P("Surfaces and material<br/>Raysect primitives")
    A -->|First opening| H("Shared housing")
    P -->|Bounds| H
    B -->|Core positions| H
    classDef input fill:#3b82f6,fill-opacity:0.16,stroke:#3b82f6
    classDef result fill:#14b8a6,fill-opacity:0.16,stroke:#0d9488
    class IDS,B,E,A input
    class F,P,H result
```

To inspect surface prescriptions, aperture outlines or polarizer geometry after scene construction, keep the result of {py:func}`~cherab.imas.ids.spectrometer.load_spectrometer_data`.
See {py:class}`~cherab.imas.ids.spectrometer.SpectrometerChannel` for the fields available before modelling.

```python
from imas import DBEntry
from raysect.optical import World

from cherab.imas.ids.spectrometer import load_spectrometer_data
from cherab.imas.observer.spectrometer import Spectrometer

with DBEntry("imas:hdf5?path=/path/to/db/spectrometer/", "r") as entry:
    ids = entry.get("spectrometer_visible")

data = load_spectrometer_data(ids)
model = Spectrometer(data, receiver="fibre_bundle", parent=World())
apertures = data.channels[0].apertures
```

### Local frames

The reader converts cylindrical IDS coordinates to global Cartesian points.
For the local basis and field units, see {py:class}`~cherab.imas.ids.optics.Geometry`.

The same change of handedness maps both outline vertices and fibre centres from IDS coordinates `(u, v)` to Raysect coordinates `(-u, v, 0)`.
The reader drops the repeated closing vertex and uses the supplied X3 direction to orient the outline.
Apply `point.transform(geometry.transform)` to place a local vertex in the scene.

### Optical surfaces

See {py:class}`~cherab.imas.ids.optics.Curvature` for the surface parameters.
For an even asphere, `geometry.centre` locates the parent vertex.
The opening can be offset from that vertex, so the builder evaluates the sag out to the most distant outline vertex before trimming the surface.

### Build the optical train

Each core becomes a `FibreOptic` with the shared core radius `fibre_radius` and a common acceptance half-angle of $\arcsin(\mathrm{NA}/n)$, where $n$ is the incident refractive index.
The optical builder combines Raysect primitives with constructive solid geometry (CSG) to trim surfaces to their openings.
It supports planar windows and diaphragms, and planar, spherical, cylindrical, parabolic, elliptical, hyperbolic and rotational even-asphere mirrors.
The reader recognises toroidal surfaces, but the builder cannot construct them.
An even asphere must stay between its vertex and rim planes over the opening.

The builder prefers tabulated {py:class}`~cherab.imas.ids.optics.MaterialProperties` over material names.
For dielectric transmission fractions with an unspecified reference path, the model uses the nominal window thickness.
When material identification fails, the loader warns and uses specular aluminium for mirrors or N-BK7 for windows.

### Fit the housing

The loader builds an absorbing box around the optics and fibre cores.
It computes principal axes from the optical-element and fibre-bundle centres and compares the box in that frame with a Cartesian box, keeping the smaller by volume.
The fit measures the primitive bounds and includes the exterior apertures in either frame.
The first aperture in each channel defines a cutout in the housing along its plasma-facing X3 axis.
If the IDS has no apertures, the walls facing the estimated exit directions are left open, with adjacent wall clearance based on the projected bounds of each final optical element.
This estimate uses the last element in IDS order, accounting for reflection at a mirror, or the fibre axis for a direct view.
The model uses a fixed housing wall thickness of 2 mm, as in the bolometer housing.

See the [spectrometer_visible IDS](https://imas-data-dictionary.readthedocs.io/en/latest/generated/ids/spectrometer_visible.html), [optical element types](https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/optical_element_identifier.html), [curvature types](https://imas-data-dictionary.readthedocs.io/en/latest/generated/identifier/curved_object_curvature_identifier.html).
