"""Seasons, flowers and fruit: what a plant looks like at a given time of year.

seasonal(payload) turns a plant payload with a "season" (and optional "flowers" and "fruit") into the
payload the geometry draws: leaf colours and density for the season, and only the flowers and fruit
that are out. It never changes the branches, so the same plant keeps the same skeleton all year.

    null    summer foliage, as before seasons existed; summer flowers and fruit show
    spring  deciduous leaves lighter and sparser; spring blossom shows
    summer  as null
    autumn  deciduous leaves turn leaves.autumn_color (or a generic orange-yellow); fruit shows
    winter  deciduous plants are bare; evergreens (conifers, palms, leaves.evergreen) are unchanged
    grasses keep their blades all year: straw-coloured in autumn and winter

Standard library only, so Blender's Python can import it.
"""

FRESH_GREEN = "#9cc45a"
AUTUMN_DEFAULT = "#c8892e"
AUTUMN_LIGHT = "#d8b040"
FRUIT_SEASONS = ("summer", "autumn")
STRAW = "#c2b07c"
GRASS_AUTUMN = "#b89a50"


def _rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def mix(a, b, t):
    """Colour a blended towards colour b by t (0..1), as #rrggbb."""
    ca, cb = _rgb(a), _rgb(b)
    return "#" + "".join(f"{max(0, min(255, round(x + (y - x) * t))):02x}" for x, y in zip(ca, cb))


def evergreen(payload):
    lv = payload["leaves"]
    if lv.get("evergreen") is not None:
        return bool(lv["evergreen"])
    return payload["archetype"] in ("conifer", "palm")


def seasonal(payload):
    """The payload as drawn in its season (see the module notes). Payloads without a season, flowers or
    fruit come back unchanged (the same object), so older plants are drawn exactly as before."""
    if payload.get("_seasoned") or not (payload.get("season") or payload.get("flowers") or payload.get("fruit")):
        return payload
    season = payload.get("season") or "summer"
    out = dict(payload)
    lv = dict(payload["leaves"])
    out["leaves"] = lv
    out["_seasoned"] = True
    if payload["archetype"] == "grass":
        # grasses keep their blades and turn straw-coloured in autumn and winter
        if season in ("autumn", "winter"):
            a = lv.get("autumn_color") or (GRASS_AUTUMN if season == "autumn" else STRAW)
            k = 0.6 if season == "autumn" else 0.8
            lv["color"], lv["color_alt"] = mix(lv["color"], a, k), mix(lv["color_alt"], a, k)
        elif season == "spring":
            lv["color"] = mix(lv["color"], FRESH_GREEN, 0.3)
            lv["color_alt"] = mix(lv["color_alt"], FRESH_GREEN, 0.3)
    elif not evergreen(payload):
        if season == "spring":
            lv["color"] = mix(lv["color"], FRESH_GREEN, 0.35)
            lv["color_alt"] = mix(lv["color_alt"], FRESH_GREEN, 0.35)
            # blossom comes before most of the leaves on spring-flowering trees and shrubs
            blossom = (payload.get("flowers") or {}).get("bloom", "spring") == "spring" and payload.get("flowers")
            lv["density"] = round(lv["density"] * (0.4 if blossom else 0.75), 4)
        elif season == "autumn":
            a = lv.get("autumn_color") or AUTUMN_DEFAULT
            lv["color"] = mix(lv["color"], a, 0.85)
            lv["color_alt"] = mix(mix(a, AUTUMN_LIGHT, 0.4), lv["color_alt"], 0.15)
            lv["density"] = round(lv["density"] * 0.85, 4)
        elif season == "winter":
            out["_bare"] = True       # no leaves; the density stays so the branches are grown as in summer
    fl = out.get("flowers")
    if fl and fl.get("bloom", "spring") != season:
        out.pop("flowers")
    if out.get("fruit") and season not in FRUIT_SEASONS:
        out.pop("fruit")
    return out


def role_colors(payload):
    """Flat colour of every material role of a payload in its season: bark, leaf, leaf_alt, and flower and
    fruit when they show."""
    p = seasonal(payload)
    out = {"bark": p["bark_color"], "leaf": p["leaves"]["color"], "leaf_alt": p["leaves"]["color_alt"]}
    if p.get("flowers"):
        out["flower"] = p["flowers"]["color"]
    if p.get("fruit"):
        out["fruit"] = p["fruit"]["color"]
    return out
