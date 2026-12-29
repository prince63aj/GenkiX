# Dashboard asset provenance

## Holographic human

- Asset: `frontend/public/human.glb`, 321,740 bytes.
- Origin: MakeHuman project [base.obj](https://github.com/makehumancommunity/makehuman/blob/master/makehuman/data/3dobjs/base.obj).
  The file header explicitly releases the mesh under CC0. See
  [MakeHuman license, section C](https://github.com/makehumancommunity/makehuman/blob/master/LICENSE.md)
  and [CC0 1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/).
- Source SHA-256 `8e761e6624b8f54536409135d1636da63b32486a90d4897f84e121d144f6fb4c`.
- Conversion retained the body group, triangulated faces, removed helper geometry,
  centered and normalized the height to two scene units, and stored indexed
  positions with 16-bit indices. The client computes normals once and supplies
  original holographic shading, mesh lines, particles and scan effects.
- GLB SHA-256 `86b9ee558d4fa82506b201cba750837cb32a58675100b0d99370bec113cc866b`.
- No MakeHuman source code, UI artwork, third-party textures or anatomy layers
  are bundled. The figure is a navigation aid.

## Interface

The GenkiX mark, fallback SVG and effects are original project artwork.
Lucide React provides the interface icons under ISC and MIT terms.
The [license notice](frontend/public/lucide-license.txt) ships in the build.
The interface uses system fonts. No remote assets, GIFs or Lottie packages
are needed. Dependency versions are recorded in `frontend/package-lock.json` and
`backend/requirements.lock`.
