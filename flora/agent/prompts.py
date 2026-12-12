from __future__ import annotations

import json

from pydantic import BaseModel, Field

from ..spec import FoliageFields, PlantSpecFields, StructureFields

CONVENTIONS = """\
You control a procedural plant generator. A plant is grown from a parametric spec:
- archetype: broadleaf (maple, oak, birch, poplar, willow), conifer (pine, spruce: straight central trunk,
  whorls of near-horizontal branches, needles), palm (unbranched trunk, crown of fronds), shrub (several stems
  from the ground, no clear trunk), grass (a tuft of arching blades from one point, no branches; leaf type blade,
  leaf size = blade width; flowers become plumes, as on pampas grass), bamboo (a clump of up to 40 straight culms,
  stems = culm count, leafy twigs on the upper part), hedge (a clipped hedge along x: hedge.length in metres,
  hedge.profile box or rounded; height is the hedge's height and crown_width_ratio its depth / height).
- crown_shape sets how branch length varies with height and so the crown's outline: spherical (widest at
  mid-crown), hemispherical (wide low, rounded top), conical (wide at the bottom, pointed top), columnar (narrow,
  equal width), tapered_columnar, flame (widest about 70% down), inverse_conical (umbrella / vase, widest at top).
- crown_width_ratio = crown width / height. trunk_ratio = fraction of the height that is bare trunk below the crown.
- Branch levels (up to 3): children per parent, down_angle from the parent (deg; 90 = horizontal off a vertical
  trunk), length_ratio (levels 2-3), curve (deg, negative bends down), segments.
- gravitropism: + branches rise (poplar ~0.4), - branches droop (willow ~ -0.85).
- Leaves: type broad / needle (conifers) / frond (palms only); density 0-1; size in metres (leaf length; needle
  spray or frond length); two foliage colours (#RRGGBB). leaf_shape (broad leaves only) is the outline of the leaf
  cards: diamond (null), ovate (apple, cherry, lilac), lanceolate (willow, olive), lobed (oak), palmate (maple).
- flowers {density, size, color, bloom} and fruit {density, size, color}: optional, null = none; never on conifers
  or palms. Add them only when blossom or fruit is clearly visible, in their visible colour, with bloom "summer".
- Kinds of plant include fruit trees (apple, cherry: broadleaf with fruit or blossom), olive (broadleaf, silvery
  lanceolate leaves), cypress (conifer, very narrow flame or columnar crown), spruce (conifer, conical, drooping
  branch tips), flowering shrubs (lilac, hydrangea) and ground cover (a shrub under 0.5 m, twice as wide as tall).
- The spec also has a season (null, spring, summer, autumn, winter) for generating plants at other times of year.
  When rebuilding an image, leave season null and give the colours you see (autumn leaves as orange leaf colours).
Rules: palms and grasses have no branch levels (palms: frond leaves, grasses: blade leaves); hedges need a hedge
block and no other archetype may have one; only bamboo has more than 12 stems; conifers have needle leaves and one stem; shrubs have
trunk_ratio <= 0.3; trunk_radius <= 10% of the height.

Plants are RANDOM: the same spec with a different seed is a different individual of the same species, so never
try to match leaf-by-leaf detail. Match the outline, proportions, density, drooping and colours.
Images are framed to fit the plant, so absolute size is not visible: estimate height from the kind of plant.
Views: 'front' is orthographic and straight-on; 'three_quarter' is from the front-right, slightly above.
"""

STRUCTURE_PLANNER = CONVENTIONS + """
You are the STRUCTURE agent. Decide what kind of plant this is and its proportions: archetype, crown_shape,
height, stems, trunk character, leaf type. Measured values (width/height, bare-trunk fraction, trunk radius) are
given; use them. Branching and foliage are decided later by another agent."""

FOLIAGE_PLANNER = CONVENTIONS + """
You are the FOLIAGE agent. The structure is fixed. Decide branching and foliage: branch levels, gravitropism,
trunk wobble, leaf density, size and shape, colours, and any visible flowers or fruit. Look at how dense the crown is, whether branches droop or
rise, how fine or coarse the foliage looks. Measured colours are given as estimates; use them unless clearly wrong."""

CRITIC = CONVENTIONS + """
You are the CRITIC. Compare the current reconstruction with the target. You get both images, an outline overlay
(RED = in the target but missing, BLUE = extra in the reconstruction), measured differences (largest first), and
the score history. The score is averaged over several seeds; a perfect reconstruction only reaches the plant's
own NOISE FLOOR (how similar two seeds of the same spec are), not 1.0. Change only what the evidence supports,
a few parameters at a time. If the reconstruction is as good as the noise allows, set matches_goal to true."""


class StructurePlan(BaseModel):
    rationale: str = Field(description="Brief reasoning: what kind of plant, which crown shape, and why.")
    structure: StructureFields


class FoliagePlan(BaseModel):
    rationale: str = Field(description="Brief reasoning about branching, drooping, density and leaves.")
    foliage: FoliageFields


class Critique(BaseModel):
    assessment: str = Field(description="One or two sentences on how close the reconstruction is.")
    issues: list[str] = Field(description="Differences, most important first. Empty if it matches.")
    matches_goal: bool
    spec: PlantSpecFields = Field(description="The revised spec (unchanged if matches_goal). Keep the seed.")


def to_json(obj) -> str:
    return json.dumps(obj, indent=2)
