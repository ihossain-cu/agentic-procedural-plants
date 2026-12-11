"""Parametric plant specification: the "procedural program" agents will edit.

The model follows the classic parametric approach to trees (in the spirit of
Weber & Penn, "Creation and Rendering of Realistic Trees", 1995): a trunk
carries up to three levels of branches; each level has its own count, angle,
length and curvature; a crown-shape function sets how branch length varies
with height, which gives the crown its outline. Leaves, needles or palm fronds
sit on the outermost branches.

Plants are stochastic: the same spec with a different `seed` gives a different
individual of the same "species". Agents therefore have to match statistics
(outline, density, proportions, colour), not exact pixels.

Units are metres and degrees. Validation errors are written for an LLM to fix.
"""

from __future__ import annotations

import re
from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

HEX_COLOR = re.compile(r"^#[0-9a-fA-F]{6}$")


class Archetype(str, Enum):
    broadleaf = "broadleaf"   # maple, oak, birch: branching trunk, broad leaves
    conifer = "conifer"       # pine, spruce: straight central trunk, whorls of branches, needles
    palm = "palm"             # unbranched trunk, crown of fronds
    shrub = "shrub"           # several stems from the ground, no clear trunk


class CrownShape(str, Enum):
    spherical = "spherical"           # longest branches at mid-crown
    hemispherical = "hemispherical"   # long branches low, rounded top
    conical = "conical"               # long at the bottom, short at the top (pine, spruce)
    columnar = "columnar"             # equal lengths: narrow, tall (poplar, cypress)
    tapered_columnar = "tapered_columnar"
    flame = "flame"                   # widest at 70% down
    inverse_conical = "inverse_conical"  # longest at the top: umbrella / vase


class LeafType(str, Enum):
    broad = "broad"
    needle = "needle"
    frond = "frond"


class Detail(str, Enum):
    full = "full"        # branches + individual leaves: close-ups and target images
    lowpoly = "lowpoly"  # trunk, main branches and crown clumps: districts with thousands of plants


class BranchLevel(BaseModel):
    """One level of branching: level 1 grows from the trunk, level 2 from level 1, and so on."""

    children: int = Field(12, ge=0, le=60, description="Branches per parent stem.")
    down_angle: float = Field(50.0, ge=0, le=140, description="Angle from the parent stem (deg); 90 = horizontal off a vertical trunk.")
    down_angle_var: float = Field(10.0, ge=0, le=60, description="Random variation of down_angle (deg).")
    length_ratio: float = Field(0.5, ge=0.05, le=1.5, description="Length relative to the parent (levels 2-3).")
    curve: float = Field(0.0, ge=-90, le=90, description="Total bend along the branch (deg); negative bends down.")
    segments: int = Field(4, ge=1, le=12)


class Leaves(BaseModel):
    type: LeafType = LeafType.broad
    density: float = Field(0.6, ge=0.0, le=1.0, description="0 = bare, 1 = dense foliage.")
    size: float = Field(0.12, ge=0.01, le=6.0, description="Leaf length (m); needle-spray or frond length for those types.")
    color: str = "#4f7f2f"
    color_alt: str = Field("#6b9a3c", description="Second foliage colour, mixed in for variation.")
    alt_fraction: float = Field(0.3, ge=0.0, le=1.0)

    @field_validator("color", "color_alt")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not HEX_COLOR.match(v):
            raise ValueError(f"colour must look like #RRGGBB, got {v!r}")
        return v.lower()


class PlantSpecFields(BaseModel):
    archetype: Archetype = Archetype.broadleaf
    crown_shape: CrownShape = CrownShape.spherical
    height: float = Field(10.0, ge=0.3, le=60.0, description="Overall height (m).")
    crown_width_ratio: float = Field(0.6, ge=0.05, le=2.0, description="Crown width / overall height.")
    trunk_ratio: float = Field(0.35, ge=0.0, le=0.9, description="Fraction of the height that is bare trunk below the crown.")
    trunk_radius: float = Field(0.25, ge=0.01, le=2.0, description="Trunk radius at the base (m).")
    trunk_taper: float = Field(0.85, ge=0.0, le=1.0, description="0 = cylinder, 1 = tapers to a point.")
    trunk_lean: float = Field(0.0, ge=0, le=30, description="Lean of the trunk from vertical (deg).")
    trunk_wobble: float = Field(5.0, ge=0, le=30, description="Random kinks along the trunk (deg).")
    stems: int = Field(1, ge=1, le=12, description="Stems from the ground (shrubs and multi-stem trees).")
    levels: list[BranchLevel] = Field(default_factory=lambda: [BranchLevel(), BranchLevel(children=6, down_angle=40, length_ratio=0.45)],
                                      max_length=3)
    phyllotaxis: float = Field(137.5, ge=0, le=360, description="Rotation between successive branches around the parent (deg).")
    gravitropism: float = Field(0.0, ge=-1.0, le=1.0, description="Branches bend up (+) or droop (-): -0.8 for weeping trees.")
    leaves: Leaves = Field(default_factory=Leaves)
    bark_color: str = "#5b4636"
    bark: Optional[Literal["smooth", "furrowed", "plated", "peeling", "ringed"]] = Field(
        None, description="Bark texture for textured renders; null = typical of the plant's kind (palms ringed, "
                          "conifers plated, pale bark peeling, shrubs smooth, other trees furrowed).")
    seed: int = Field(0, ge=0, le=2**31 - 1)

    @field_validator("bark_color")
    @classmethod
    def _hex(cls, v: str) -> str:
        if not HEX_COLOR.match(v):
            raise ValueError(f"colour must look like #RRGGBB, got {v!r}")
        return v.lower()


class PlantSpec(PlantSpecFields):
    detail: Detail = Detail.full

    @model_validator(mode="after")
    def _check(self) -> "PlantSpec":
        errs = []
        if self.archetype == Archetype.palm:
            if self.levels:
                errs.append("palms have no branch levels: set levels to []")
            if self.leaves.type != LeafType.frond:
                errs.append("palms need leaves.type 'frond'")
        elif self.leaves.type == LeafType.frond:
            errs.append("leaves.type 'frond' is only for palms")
        if self.archetype == Archetype.conifer and self.leaves.type != LeafType.needle:
            errs.append("conifers need leaves.type 'needle'")
        if self.archetype != Archetype.palm and not self.levels:
            errs.append("trees and shrubs need at least one branch level")
        if self.archetype == Archetype.shrub and self.trunk_ratio > 0.3:
            errs.append("shrubs branch low: trunk_ratio must be at most 0.3")
        if self.stems > 1 and self.archetype in (Archetype.conifer, Archetype.palm):
            errs.append("conifers and palms have a single stem")
        if self.trunk_radius > 0.1 * self.height:
            errs.append(f"trunk_radius {self.trunk_radius} m is too thick for a {self.height} m plant (max 10% of height)")
        if errs:
            raise ValueError("; ".join(errs))
        return self

    def payload(self) -> dict:
        """Plain dict for the geometry code (which runs inside Blender without pydantic)."""
        out = self.model_dump(mode="json")
        if out.get("bark") is None:      # absent unless set, so payloads (and their hashes) stay as they were
            out.pop("bark", None)
        return out


def validate_spec(data: dict) -> tuple[PlantSpec | None, list[str]]:
    try:
        return PlantSpec.model_validate(data), []
    except Exception as exc:
        if callable(getattr(exc, "errors", None)):
            out = []
            for e in exc.errors():
                loc = ".".join(str(p) for p in e.get("loc", ()))
                msg = str(e.get("msg", "")).removeprefix("Value error, ")
                out.append(f"{loc}: {msg}" if loc else msg)
            return None, out
        return None, [str(exc)]


# --------------------------------------------------------------------- presets
def _lv(**kw) -> dict:
    return BranchLevel(**kw).model_dump(mode="json")


PRESETS: dict[str, dict] = {
    "maple": dict(
        archetype="broadleaf", crown_shape="spherical", height=12, crown_width_ratio=0.75, trunk_ratio=0.3,
        trunk_radius=0.28, levels=[_lv(children=14, down_angle=55, curve=-10), _lv(children=7, down_angle=40, length_ratio=0.5),
                                   _lv(children=4, down_angle=35, length_ratio=0.45, segments=2)],
        leaves=dict(type="broad", density=0.75, size=0.14, color="#4a7a2c", color_alt="#6d9b3a"),
    ),
    "oak": dict(
        archetype="broadleaf", crown_shape="hemispherical", height=14, crown_width_ratio=1.1, trunk_ratio=0.25,
        trunk_radius=0.5, trunk_wobble=12, levels=[_lv(children=10, down_angle=70, down_angle_var=15, curve=-20, segments=6),
                                                   _lv(children=6, down_angle=45, length_ratio=0.55, curve=15),
                                                   _lv(children=4, down_angle=40, length_ratio=0.4, segments=2)],
        leaves=dict(type="broad", density=0.7, size=0.12, color="#3f6b2a", color_alt="#5a7f33"), bark_color="#4a3f35",
    ),
    "birch": dict(
        archetype="broadleaf", crown_shape="tapered_columnar", height=15, crown_width_ratio=0.45, trunk_ratio=0.3,
        trunk_radius=0.16, trunk_wobble=6, gravitropism=-0.2,
        levels=[_lv(children=26, down_angle=42, curve=-25), _lv(children=6, down_angle=35, length_ratio=0.5, curve=-20),
                _lv(children=3, down_angle=35, length_ratio=0.45, segments=2)],
        leaves=dict(type="broad", density=0.8, size=0.08, color="#7a9e3a", color_alt="#9bb84a"), bark_color="#e8e4da",
    ),
    "poplar": dict(
        archetype="broadleaf", crown_shape="columnar", height=20, crown_width_ratio=0.22, trunk_ratio=0.12,
        trunk_radius=0.3, trunk_wobble=3, gravitropism=0.4,
        levels=[_lv(children=30, down_angle=22, down_angle_var=6), _lv(children=5, down_angle=25, length_ratio=0.5)],
        leaves=dict(type="broad", density=0.8, size=0.09, color="#3f6f2a", color_alt="#557f30"),
    ),
    "willow": dict(
        archetype="broadleaf", crown_shape="hemispherical", height=11, crown_width_ratio=1.0, trunk_ratio=0.3,
        trunk_radius=0.35, trunk_wobble=10, gravitropism=-0.85,
        levels=[_lv(children=12, down_angle=55, curve=-20), _lv(children=8, down_angle=30, length_ratio=0.9, curve=-40, segments=8)],
        leaves=dict(type="broad", density=0.8, size=0.1, color="#8aa34a", color_alt="#a6b85a"),
    ),
    "pine": dict(
        archetype="conifer", crown_shape="conical", height=18, crown_width_ratio=0.38, trunk_ratio=0.2,
        trunk_radius=0.3, trunk_wobble=2, phyllotaxis=72,
        levels=[_lv(children=40, down_angle=85, down_angle_var=6, curve=-10), _lv(children=6, down_angle=50, length_ratio=0.35, segments=2)],
        leaves=dict(type="needle", density=0.8, size=0.5, color="#2c4a2a", color_alt="#36573a"), bark_color="#5a4232",
    ),
    "palm": dict(
        archetype="palm", crown_shape="spherical", height=10, crown_width_ratio=0.6, trunk_ratio=0.85,
        trunk_radius=0.2, trunk_taper=0.3, trunk_lean=8, trunk_wobble=3, levels=[],
        leaves=dict(type="frond", density=0.6, size=3.2, color="#4d7a2a", color_alt="#6a8f35"), bark_color="#7a6a55",
    ),
    "shrub": dict(
        archetype="shrub", crown_shape="hemispherical", height=1.6, crown_width_ratio=1.3, trunk_ratio=0.05,
        trunk_radius=0.04, stems=5, trunk_wobble=15,
        levels=[_lv(children=6, down_angle=45, curve=-10), _lv(children=4, down_angle=40, length_ratio=0.5, segments=2)],
        leaves=dict(type="broad", density=0.9, size=0.06, color="#3d6b30", color_alt="#4f7d38"),
    ),
}


def preset(name: str, **overrides) -> PlantSpec:
    data = {**PRESETS[name], **overrides}
    return PlantSpec.model_validate(data)


# ---------------------------------------------------------------- agent stages
# The agents work in two stages. The structure stage decides what kind of plant it is and its
# proportions; the foliage stage decides branching and leaves. These are the LLM-facing schemas.

class StructureFields(BaseModel):
    archetype: Archetype
    crown_shape: CrownShape
    height: float = Field(..., ge=0.3, le=60.0, description="Overall height (m); not visible in an image, estimate from the kind of plant.")
    crown_width_ratio: float = Field(..., ge=0.05, le=2.0, description="Crown width / height (the measured width/height of the image).")
    trunk_ratio: float = Field(..., ge=0.0, le=0.9, description="Fraction of the height that is bare trunk below the crown.")
    trunk_radius: float = Field(..., ge=0.01, le=2.0)
    trunk_taper: float = Field(0.85, ge=0.0, le=1.0)
    trunk_lean: float = Field(0.0, ge=0, le=30)
    stems: int = Field(1, ge=1, le=12)
    leaf_type: LeafType


class FoliageFields(BaseModel):
    levels: list[BranchLevel] = Field(..., max_length=3, description="Branch levels; empty only for palms.")
    phyllotaxis: float = Field(137.5, ge=0, le=360)
    gravitropism: float = Field(0.0, ge=-1.0, le=1.0, description="+ branches rise, - branches droop (weeping < -0.5).")
    trunk_wobble: float = Field(5.0, ge=0, le=30)
    leaf_density: float = Field(..., ge=0.0, le=1.0)
    leaf_size: float = Field(..., ge=0.01, le=6.0)
    leaf_color: str
    leaf_color_alt: str
    bark_color: str


TEMPLATES = {"broadleaf": "maple", "conifer": "pine", "palm": "palm", "shrub": "shrub"}


def structure_of(spec: dict) -> dict:
    keys = StructureFields.model_fields.keys() - {"leaf_type"}
    return {**{k: spec[k] for k in keys}, "leaf_type": spec["leaves"]["type"]}


def foliage_of(spec: dict) -> dict:
    lv = spec["leaves"]
    return {"levels": spec["levels"], "phyllotaxis": spec["phyllotaxis"], "gravitropism": spec["gravitropism"],
            "trunk_wobble": spec["trunk_wobble"], "leaf_density": lv["density"], "leaf_size": lv["size"],
            "leaf_color": lv["color"], "leaf_color_alt": lv["color_alt"], "bark_color": spec["bark_color"]}


def merge(structure: dict, foliage: dict, base: dict | None = None) -> dict:
    """Combine a structure and a foliage dict (plus anything else from base) into a full spec dict."""
    base = dict(base or PlantSpec().model_dump(mode="json"))
    s = {k: v for k, v in structure.items() if k != "leaf_type"}
    out = {**base, **s, "levels": foliage["levels"], "phyllotaxis": foliage["phyllotaxis"],
           "gravitropism": foliage["gravitropism"], "trunk_wobble": foliage["trunk_wobble"],
           "bark_color": foliage["bark_color"]}
    out["leaves"] = {**base.get("leaves", {}), "type": structure.get("leaf_type", base.get("leaves", {}).get("type")),
                     "density": foliage["leaf_density"], "size": foliage["leaf_size"],
                     "color": foliage["leaf_color"], "color_alt": foliage["leaf_color_alt"]}
    return out


def template_foliage(archetype: str) -> dict:
    """Typical branching and leaves for an archetype (from its representative preset)."""
    return foliage_of(preset(TEMPLATES[archetype]).model_dump(mode="json"))


def apply_measurements(spec: dict, m: dict) -> tuple[dict, list[str]]:
    """Set the parameters that calibrated image measurements recover accurately (see the seed study):
    crown width ratio, bare-trunk fraction, trunk radius, foliage and bark colour."""
    out = {**spec, "leaves": dict(spec["leaves"])}
    changed = []

    def setv(key, value, holder=out):
        if value is not None and abs((holder.get(key) or 0) - value) > 1e-9 if not isinstance(value, str) else holder.get(key) != value:
            changed.append(f"{key}: {holder.get(key)} -> {value}")
            holder[key] = value

    if m.get("aspect"):
        setv("crown_width_ratio", round(min(max(m["aspect"], 0.05), 2.0), 3))
    weeping = spec.get("gravitropism", 0) < -0.5 or (m.get("crown_base") or 0) < 0.03
    if m.get("crown_base") is not None and not weeping and spec["archetype"] != "palm":
        setv("trunk_ratio", round(min(max(m["crown_base"], 0.0), 0.9 if spec["archetype"] != "shrub" else 0.3), 3))
    if spec["archetype"] == "palm" and m.get("crown_base") is not None:
        setv("trunk_ratio", round(min(max(m["crown_base"] + 0.03, 0.5), 0.9), 3))
    if m.get("trunk_radius_ratio_estimate"):
        r = round(m["trunk_radius_ratio_estimate"] * spec["height"], 3)
        setv("trunk_radius", min(max(r, 0.01), 0.1 * spec["height"]))
    if m.get("foliage_color_estimate"):
        setv("color", m["foliage_color_estimate"], out["leaves"])
    if m.get("wood_color_rendered") and m.get("trunk_width") is not None:
        w = m["wood_color_rendered"].lstrip("#")
        rgb = [min(255, round(int(w[i:i + 2], 16) / 0.65)) for i in (0, 2, 4)]
        setv("bark_color", "#{:02x}{:02x}{:02x}".format(*rgb))
    return out, changed
