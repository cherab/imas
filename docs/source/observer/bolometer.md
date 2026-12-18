# Bolometer

| IMAS IDS    | Data Dictionary (DD) version | Support                                            |
| ----------- | ---------------------------- | -------------------------------------------------- |
| `bolometer` | v4.1.0 and later             | Pinhole and collimator cameras with foil detectors |

## Load the cameras and select a foil

Use the IMAS URI for the entry containing your `bolometer` IDS.

```python
from raysect.optical import World

from cherab.imas.observer import load_bolometers

world = World()
cameras = load_bolometers(
    "imas:hdf5?path=/path/to/db/bolometer/",
    parent=world,
)
camera = cameras[0]
foil = camera[0]
slit = foil.slit
```

See {py:func}`~cherab.imas.observer.load_bolometers` for parameters and return values.

Several foils can share a slit, so the slit and foil indices need not match.
With an emitting plasma in the same world, call `camera.observe()` to obtain the power in watts for each foil.

See the [bolometer notebook](../notebooks/observer/bolometer.ipynb) for a worked example.

(bolometer-scene-graph)=

## Raysect scene graph

Solid arrows show the parent–child relationships for one camera.
The dashed arrow shows which slit a foil targets.

```{md-mermaid}
flowchart TD
    accDescr: Each camera owns its housing, foils and slits. Each foil references a slit, which owns the ray target.
    W([World]) --> C("BolometerCamera<br/>camera = cameras[i]")
    C --> H("Primitive<br/>Absorbing housing")
    C --> F("BolometerFoil<br/>foil = camera[j]")
    C --> S("BolometerSlit<br/>camera.slits[k]")
    F -.->|references| S
    S --> T("Target box<br/>slit.target")
    classDef instrument fill:#3b82f6,fill-opacity:0.16,stroke:#3b82f6
    classDef geometry fill:#f97316,fill-opacity:0.16,stroke:#ea751c
    classDef observer fill:#14b8a6,fill-opacity:0.16,stroke:#0d9488
    class C instrument
    class H,S,T geometry
    class F observer
```

Set `camera.transform` to move the housing, slits and foils together.
To move several cameras as a unit, pass the same intermediate Raysect `Node` as their parent.

## For developers

### From IDS channels to camera components

See {py:func}`~cherab.imas.ids.bolometer.load_cameras` for the IDS reader and {py:class}`~cherab.imas.ids.bolometer.BoloChannel` for the channel fields.

```{md-mermaid}
flowchart TD
    accDescr: Camera type determines whether the loader shares the first slit or builds a slit for each channel. Each detector becomes a foil.
    C["camera[i]"] --> A{"Camera type"}
    A -->|Pinhole| P["First channel's first aperture"]
    A -->|Collimator| K["Each channel's outer apertures"]
    P --> S("One shared slit")
    K --> T("One slit per channel")
    C --> D["channel[j].detector"]
    D --> F("One foil per channel")
    S -->|Target| F
    T -->|Target| F
    classDef input fill:#3b82f6,fill-opacity:0.16,stroke:#3b82f6
    classDef result fill:#14b8a6,fill-opacity:0.16,stroke:#0d9488
    class C,P,K,D input
    class S,T,F result
```

### Place the foils and slits

The reader converts each detector and aperture centre to a Cartesian point.
For rectangles it uses IDS X2, X1 and X3 as the Raysect x, y and z axes and swaps the two widths accordingly.
For circles it constructs two orthogonal directions perpendicular to X3.
The camera builder supports circular and rectangular foils and slits.
Outline geometry can be read but cannot be used to build a foil or slit.

For a collimator, the first `subcollimators_n` apertures of each channel form the outer layer.
When several rectangular openings share a row, the loader targets a single slit spanning the row and cuts individual holes in the housing.

### Build the absorbing housing

The loader derives a camera frame from the centres and axes of the outer slits.
It fits a box around the foils and slits, then subtracts an inner box and the outer aperture cutouts to form 2 mm walls.
For collimators it also cuts holes into 0.5 mm internal plates and joins the plates to the housing.
The resulting primitive uses Raysect's `AbsorbingSurface`.
