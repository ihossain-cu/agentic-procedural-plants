"""Plant surface materials for textured renders (Eevee / Cycles).

Workbench, the measurements, the previews and the seed studies use only the flat colours. With
textured=True, flora.export.raw_mesh adds UVs and a "pbr" descriptor to each material (the same
format as pba.materials):

    bark      {"pattern": "bark", "style": furrowed | plated | peeling | ringed | smooth, "scale_m", ...}
    leaf      {"pattern": "leaf", ...}   colour noise across a leaf card or crown clump
    flower    {"pattern": "leaf", ...}   the same noise, paler accent (flora 0.7)
    fruit     {"pattern": "none", ...}   plain, slightly glossy (flora 0.7)

The bark style comes from PlantSpec.bark, or from the plant's kind when that is null (see bark_style).
Standard library only, so Blender's Python can import it.
"""

BARK_STYLES = ("smooth", "furrowed", "plated", "peeling", "ringed")

# style -> (scale_m, roughness, accent shade)
BARK = {
    "smooth": (0.3, 0.6, 0.8),
    "furrowed": (0.12, 0.95, 0.45),
    "plated": (0.18, 0.9, 0.5),
    "peeling": (0.25, 0.7, 0.25),
    "ringed": (0.12, 0.85, 0.7),
}


def _rgb(hex_color):
    h = hex_color.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _shade(hex_color, k):
    return "#" + "".join(f"{max(0, min(255, round(c * k))):02x}" for c in _rgb(hex_color))


def bark_style(payload):
    """PlantSpec.bark, or the style typical of the plant's kind: palms ringed, conifers plated, pale
    bark (birch) peeling, shrubs, hedges and grass stalks smooth, bamboo ringed, other trees furrowed."""
    if payload.get("bark"):
        return payload["bark"]
    arch = payload.get("archetype", "broadleaf")
    if arch == "palm":
        return "ringed"
    if arch == "conifer":
        return "plated"
    if arch in ("shrub", "hedge", "grass"):
        return "smooth"
    if arch == "bamboo":
        return "ringed"
    r, g, b = _rgb(payload.get("bark_color", "#5b4636"))
    return "peeling" if 0.2126 * r + 0.7152 * g + 0.0722 * b > 170 else "furrowed"


def pbr_for(role, color, payload):
    """The descriptor of one material role (bark, leaf, leaf_alt, flower, fruit) of a plant payload."""
    if role == "bark":
        style = bark_style(payload)
        scale, rough, shade = BARK[style]
        return {"pattern": "bark", "style": style, "scale_m": scale, "roughness": rough, "metallic": 0.0,
                "accent": _shade(color, shade), "weathering": 0.0}
    low = payload.get("detail", "full") == "lowpoly"
    if role == "fruit":       # smooth and a little glossy
        return {"pattern": "none", "scale_m": 0.1, "roughness": 0.35, "metallic": 0.0,
                "accent": _shade(color, 0.75), "weathering": 0.0}
    if role == "flower":      # petals: soft colour noise like leaves, matte
        return {"pattern": "leaf", "scale_m": 0.6 if low else 0.25, "roughness": 0.7, "metallic": 0.0,
                "accent": _shade(color, 0.85), "weathering": 0.0}
    # cards have 0-1 UVs (a quarter of a card per noise cell); crown clumps have metric UVs
    return {"pattern": "leaf", "scale_m": 0.6 if low else 0.25, "roughness": 0.55, "metallic": 0.0,
            "accent": _shade(color, 0.7), "weathering": 0.0}
