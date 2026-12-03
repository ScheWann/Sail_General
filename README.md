# Sail: Reusable Ribbon Encoding

<div align="center">
  <img src="Image/Glyph_Reuse_Combined.png" width="720" alt="Ribbon encoding"/>
  <br/><br/>
  <p>
    <a href="https://github.com/ScheWann/Sail">Sail (main system)</a> ·
    <a href="https://schewann.github.io/Sail_General/">Quick Start</a>
  </p>
</div>

## Overview

Many scientific datasets attach several scalar signals to points along a 3D curve, such as a particle trajectory or a vessel centerline. These signals are usually read from separate 1D plots, which loses the spatial context of the curve. This repository provides the **ribbon encoding** from [Sail](https://github.com/ScheWann/Sail) as a standalone, reusable React component. In Sail, the encoding shows multiple multi-omics datasets on reconstructed 3D chromatin models. Here, the same encoding shows any set of quantitative attributes defined along a 3D curvilinear structure. Each attribute is read *in place* on the structure, in a single view. Any dataset that follows the JSON format below can be rendered without changes to the code.

## Ribbon Encoding

The structure is drawn as a bead-stick model. Each bead is a sample point along the curve, and the curve connecting the beads is the backbone, rendered as a tube with start (`s`) and end (`e`) markers.

| Element | Encoding |
| --- | --- |
| **Bead polygon** | Each bead has a regular polygon, with one vertex per channel. Each channel keeps the same vertex (angular position) on every bead, so it always appears in the same direction. |
| **Fin** | At each bead, the channel value is drawn as a radial fin that extends from that channel's vertex. Fin length is proportional to the normalized value, with optional `v^gamma` remapping. The fins at one bead show that bead's full multi-channel profile. |
| **Ribbon** | Fins of the same channel on adjacent beads are connected into a continuous ribbon-like surface along the backbone. The ribbon shows how each channel varies between neighbouring beads. |
| **Interaction** | Per-channel toggles, gamma remapping, tube and vessel-overlay toggles, and box-select to hide individual curves. |

## Demo Datasets

Two demo datasets from outside biology are included. The same encoding renders both, with no changes.

### 1. TURB-Lagr: Lagrangian turbulence

- **Source:** [smart-turb.roma2.infn.it](https://smart-turb.roma2.infn.it). This is a direct numerical simulation of homogeneous isotropic turbulence (`1024³`, `Re_λ = 2310`). The demo uses a subset of about 140 MB from `full_traj_tracers.h5`.
- **Backbone:** the trajectory of a tracer particle. Beads are its sampled time steps.
- **Channels:** `u_mag`, `a_mag`, `omega_mag`, `eps`, `vortex_fraction`, `helicity`.
- **What it shows:** beads that are neighbours in *space* have similar ribbon profiles, even when they are far apart along the trajectory. As a result, the flow field forms visible 3D domains.

### 2. Intracranial aneurysm: CFD hemodynamics

- **Source:** [Zenodo 10.5281/zenodo.19455127](https://zenodo.org/records/19455127), licensed CC BY 4.0. This dataset holds CFD hemodynamic fields on the real Aneurisk geometry `C0099.vtp`, together with its VMTK `centerlines.vtp`.
- **Backbone:** the vessel centerline. Beads are sampled points along it.
- **Channels:** `TAWSS`, `OSI`, `TAWSSG`, `Lambda2`, curvature, and related wall fields.
- **What it shows:** multiple hemodynamic metrics read along the artery on the geometry itself, instead of on an arc-length plot. The aneurysm sac is highlighted.

## Quick Start

**Requirements:** Node.js 18+ (LTS recommended) and npm 9+.

```bash
cd Frontend
npm install
npm run dev
```

**Main dependencies:** React 19, Three.js, [`@react-three/fiber`](https://github.com/pmndrs/react-three-fiber), and `@react-three/drei`.

## Data Format

To render your own data, write it as JSON with this structure:

```jsonc
{
  "meta":     { "title": "...", "description": "...", "unit": "..." },
  "channels": ["u_mag", "a_mag", "..."],
  "objects":  [
    { "objectId": 0, "label": "...",
      "points": [ { "x": 0, "y": 0, "z": 0, "values": [0.1, 0.4, "..."] } ] }
  ]
}
```

- `channels` lists the signal names.
- Each object is one curve (one backbone).
- Each point is one bead. The length of its `values` array must equal the number of channels, and the values must be in the same order as `channels`.

For complete examples, see `Frontend/public/turb_glyph.json` and `Frontend/public/aneurysm_glyph.json`. The TypeScript schema is the `GlyphDataset` interface in `Frontend/src/GlyphView3D.tsx`.

## Adding Your Own Dataset

1. Export your data to the JSON format above.
2. Put the file in `Frontend/public/`.
3. Register it in `AVAILABLE_DATASETS` in `Frontend/src/GlyphView3D.tsx`.

## Minimal Usage

`GlyphView3D` loads every dataset registered in `AVAILABLE_DATASETS` from `Frontend/public/`:

```tsx
import GlyphView3D from "./GlyphView3D";

export default function Example() {
  return (
    <div style={{ width: "100vw", height: "100vh" }}>
      <GlyphView3D />
    </div>
  );
}
```

## When to Use This Encoding

- You want to read multiple quantitative attributes in place on a 3D curvilinear structure, without dimensionality reduction.
- You want to compare spatial neighbours that belong to different curves in a shared 3D space.
- Your analysis needs both the geometry and the values at each bead in a single view.

## Citation

If you use this encoding, please cite the Sail paper (currently under review). See the [Sail repository](https://github.com/ScheWann/Sail#citation) for the BibTeX entry.

## License

MIT License. The demo datasets keep their original licenses. The aneurysm data is licensed CC BY 4.0.
