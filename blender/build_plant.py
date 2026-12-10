"""Build and render plants inside Blender (runs in Blender's own Python).

Geometry comes from flora/geometry.py (plain Python, unit-tested outside Blender);
this script only writes meshes, places objects and renders. Each plant is ONE
mesh object with three materials (bark, leaf, leaf_alt). Leaves are single-sided
cards; Blender renders both sides by default.

Single plant:
    blender -b --factory-startup --python blender/build_plant.py -- \
        --payload plant.json --out-dir runs/abc --views front,three_quarter --resolution 512
Batch (many independent plants, one Blender process):
    ... -- --batch batch.json --views front --resolution 512
Scene (many placed plants; identical ones share a mesh):
    ... -- --scene scene.json --out-dir runs/xyz --views aerial,top
    scene.json: {"meshes": {"<key>": <payload>}, "instances": [{"key": .., "placement": {"x","y","rotation_deg","scale"}}]}
"""

import argparse
import json
import math
import os
import sys
import time

import bpy
from mathutils import Vector

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from flora.geometry import MATERIALS, build_plant  # noqa: E402  (plain Python, no dependencies)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--payload")
    p.add_argument("--out-dir")
    p.add_argument("--batch")
    p.add_argument("--scene")
    p.add_argument("--views", default="front")
    p.add_argument("--resolution", type=int, default=512)
    p.add_argument("--engine", default="WORKBENCH", choices=["WORKBENCH", "EEVEE", "CYCLES"])
    p.add_argument("--save-blend", default=None)
    return p.parse_args(argv)


def srgb_to_linear(c):
    return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(hex_color):
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i:i + 2], 16) / 255.0 for i in (0, 2, 4))
    return (srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b), 1.0)


class Materials:
    """One Blender material per (role, colour), shared by every plant that uses it."""

    def __init__(self):
        self.cache = {}

    def get(self, role, hex_color):
        key = (role, hex_color.lower())
        if key not in self.cache:
            rgba = hex_to_rgba(hex_color)
            mat = bpy.data.materials.new(f"{role}_{hex_color.lstrip('#')}")
            mat.diffuse_color = rgba
            mat.use_nodes = True
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            if bsdf is not None:
                bsdf.inputs["Base Color"].default_value = rgba
                bsdf.inputs["Roughness"].default_value = 0.9 if role == "bark" else 0.6
            self.cache[key] = mat
        return self.cache[key]

    def for_spec(self, spec):
        colors = {"bark": spec["bark_color"], "leaf": spec["leaves"]["color"], "leaf_alt": spec["leaves"]["color_alt"]}
        return [self.get(role, colors[role]) for role in MATERIALS]


def mesh_from_geometry(name, g, materials):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(g.verts, [], g.faces)
    for mat in materials:
        mesh.materials.append(mat)
    mesh.polygons.foreach_set("material_index", g.face_materials)
    mesh.update()
    return mesh


def place_object(name, mesh, placement, coll):
    obj = bpy.data.objects.new(name, mesh)
    s = placement.get("scale", 1.0)
    obj.location = (placement.get("x", 0.0), placement.get("y", 0.0), 0.0)
    obj.rotation_euler = (0.0, 0.0, math.radians(placement.get("rotation_deg", 0.0)))
    obj.scale = (s, s, s)
    coll.objects.link(obj)
    return obj


def reset_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    coll = bpy.data.collections.new("plants")
    scene.collection.children.link(coll)
    return scene, coll


def make_camera(bbox, view):
    x0, x1, y0, y1, _, top = bbox
    center = Vector(((x0 + x1) / 2, (y0 + y1) / 2, top / 2))
    cam_data = bpy.data.cameras.new(f"cam_{view}")
    cam = bpy.data.objects.new(f"cam_{view}", cam_data)
    bpy.context.scene.collection.objects.link(cam)
    if view == "front":
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(x1 - x0, top) * 1.1
        cam.location = Vector((center.x, y0 - 50.0, center.z))
        cam.rotation_euler = (math.radians(90), 0.0, 0.0)
    elif view == "top":
        cam_data.type = "ORTHO"
        cam_data.ortho_scale = max(x1 - x0, y1 - y0) * 1.05
        cam.location = Vector((center.x, center.y, top + 100.0))
    elif view in ("three_quarter", "aerial"):
        az, el = (math.radians(35), math.radians(15)) if view == "three_quarter" else (math.radians(30), math.radians(40))
        cam_data.lens = 50.0
        radius = math.sqrt(((x1 - x0) / 2) ** 2 + ((y1 - y0) / 2) ** 2 + (top / 2) ** 2)
        dist = radius / math.sin(cam_data.angle / 2) * 1.05
        direction = Vector((math.sin(az) * math.cos(el), -math.cos(az) * math.cos(el), math.sin(el)))
        cam.location = center + direction * dist
        cam.rotation_euler = (-direction).to_track_quat("-Z", "Y").to_euler()
    else:
        raise ValueError(f"unknown view {view!r}")
    cam_data.clip_end = max(2000.0, 4 * (x1 - x0 + y1 - y0 + top))
    return cam


def setup_render(scene, engine, res):
    if engine == "WORKBENCH":
        scene.render.engine = "BLENDER_WORKBENCH"
        shading = scene.display.shading
        shading.light = "STUDIO"
        shading.color_type = "MATERIAL"
        try:
            shading.show_cavity = True
        except AttributeError:
            pass
    elif engine == "EEVEE":
        for name in ("BLENDER_EEVEE_NEXT", "BLENDER_EEVEE"):
            try:
                scene.render.engine = name
                break
            except TypeError:
                continue
    else:
        scene.render.engine = "CYCLES"
        scene.cycles.samples = 64
    if engine != "WORKBENCH":
        sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN"))
        sun.data.energy = 3.0
        sun.rotation_euler = (math.radians(50), 0, math.radians(30))
        scene.collection.objects.link(sun)
        world = bpy.data.worlds.new("world")
        world.color = (0.8, 0.8, 0.8)
        scene.world = world
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.render.resolution_x = res
    scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    try:
        scene.view_settings.view_transform = "Standard"
    except TypeError:
        pass


def render_views(scene, bbox, views, out_dir):
    renders = {}
    for view in [v.strip() for v in views.split(",") if v.strip()]:
        scene.camera = make_camera(bbox, view)
        path = os.path.abspath(os.path.join(out_dir, f"{view}.png"))
        scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        renders[view] = path
    return renders


def run_one(payload_path, out_dir, views, resolution, engine, save_blend=None):
    with open(payload_path) as fh:
        spec = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    scene, coll = reset_scene()
    t0 = time.time()
    g, stats = build_plant(spec)
    mesh = mesh_from_geometry("plant", g, Materials().for_spec(spec))
    place_object("plant", mesh, {}, coll)
    t_build = time.time() - t0
    setup_render(scene, engine, resolution)
    bbox = g.bbox()
    renders = render_views(scene, bbox, views, out_dir)
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(save_blend))
    x0, x1, y0, y1, _, top = bbox
    out = {
        "renders": renders, "objects": 1, "vertices": len(g.verts), "faces": len(g.faces), **stats,
        "bbox_m": [round(x1 - x0, 2), round(y1 - y0, 2), round(top, 2)], "build_seconds": round(t_build, 3),
        "blender_version": bpy.app.version_string,
        "blend_file": os.path.abspath(save_blend) if save_blend else None,
    }
    with open(os.path.join(out_dir, "stats.json"), "w") as fh:
        json.dump(out, fh, indent=2)


def run_scene(scene_path, out_dir, views, resolution, engine, save_blend=None):
    t0 = time.time()
    with open(scene_path) as fh:
        spec = json.load(fh)
    os.makedirs(out_dir, exist_ok=True)
    scene, coll = reset_scene()
    mats = Materials()
    meshes, geoms = {}, {}
    for key, payload in spec["meshes"].items():
        g, _ = build_plant(payload)
        geoms[key] = g
        meshes[key] = mesh_from_geometry(f"mesh_{len(meshes)}", g, mats.for_spec(payload))
    bounds = [math.inf, -math.inf, math.inf, -math.inf, 0.0, 0.0]
    faces = 0
    for k, inst in enumerate(spec["instances"]):
        pl = inst.get("placement") or {}
        place_object(f"p{k}", meshes[inst["key"]], pl, coll)
        b = geoms[inst["key"]].bbox(pl)
        bounds = [min(bounds[0], b[0]), max(bounds[1], b[1]), min(bounds[2], b[2]), max(bounds[3], b[3]),
                  0.0, max(bounds[5], b[5])]
        faces += len(geoms[inst["key"]].faces)
    t_build = time.time() - t0
    setup_render(scene, engine, resolution)
    t1 = time.time()
    renders = render_views(scene, bounds, views, out_dir)
    t_render = time.time() - t1
    if save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(save_blend))
    out = {
        "renders": renders, "instances": len(spec["instances"]), "unique_meshes": len(meshes),
        "objects": len(coll.objects), "faces_in_scene": faces, "materials": len(mats.cache),
        "extent_m": [round(bounds[1] - bounds[0], 1), round(bounds[3] - bounds[2], 1), round(bounds[5], 1)],
        "build_seconds": round(t_build, 2), "render_seconds": round(t_render, 2),
        "blender_version": bpy.app.version_string,
    }
    with open(os.path.join(out_dir, "stats.json"), "w") as fh:
        json.dump(out, fh, indent=2)


def main():
    args = parse_args()
    if args.batch:
        with open(args.batch) as fh:
            jobs = json.load(fh)
        for job in jobs:
            try:
                run_one(job["payload"], job["out_dir"], args.views, args.resolution, args.engine)
            except Exception as exc:
                print(f"batch item failed: {job['out_dir']}: {exc}", file=sys.stderr)
    elif args.scene:
        run_scene(args.scene, args.out_dir, args.views, args.resolution, args.engine, args.save_blend)
    else:
        run_one(args.payload, args.out_dir, args.views, args.resolution, args.engine, args.save_blend)


if __name__ == "__main__":
    main()
