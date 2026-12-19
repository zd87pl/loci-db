"""Procedural Blender 5.3.1 PBR renderer for the Unitree G1 'Where is the mug?' demo.

Builds a sunlit modern architectural loft, articulated Unitree G1-style humanoid,
glossy terracotta ceramic mug, and per-panel 3D spatial-memory / VLM-scan overlays
from ``trajectory.json``.

Usage (via Blender 5.3.1)::

    /Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup \\
        --python examples/humanoid_mug_demo/blender_render.py -- \\
        --trajectory examples/humanoid_mug_demo/output/trajectory.json \\
        --panel both --engine eevee
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import bmesh
import bpy
from mathutils import Euler, Vector

DEFAULT_TRAJECTORY = Path("examples/humanoid_mug_demo/output/trajectory.json")
DEFAULT_OUTPUT_DIR = Path("examples/humanoid_mug_demo/output")

# Mug dimensions (hero-scaled slightly so it pops cleanly in 640x720 wide 3/4 views).
# Center of mug sits 0.065 m above tabletop (matches perch Z offsets in trajectory.json).
MUG_HEIGHT = 0.13
MUG_HALF_H = MUG_HEIGHT * 0.5
MUG_OUTER_R = 0.049
MUG_BASE_R = 0.043
MUG_WALL_T = 0.0065

# Humanoid joint geometry (meters, feet flat at Z=0.0, top of head ~1.32 m).
HIP_HALF_W = 0.100
FOOT_SOLE_H = 0.065
SHIN_LEN = 0.305
THIGH_LEN = 0.310
HIP_REST_Z = FOOT_SOLE_H + SHIN_LEN + THIGH_LEN  # 0.680 m
TORSO_Z_REL = 0.082
SHOULDER_X = 0.0
SHOULDER_Y = 0.180
SHOULDER_Z_REL = 0.278
UPPER_ARM_LEN = 0.222
FOREARM_LEN = 0.224
NECK_X = 0.014
NECK_Z_REL = 0.352
STRIDE_LEN = 0.85

# Palette (sRGB hex converted to linear RGB inside material builder).
HEX_PLASTER = "#E2D9CC"
HEX_PLASTER_TRIM = "#CFC5B6"
HEX_BRONZE = "#231F1C"
HEX_OAK = "#9E7148"
HEX_OAK_DARK = "#734D2E"
HEX_WALNUT = "#3B2619"
HEX_MARBLE_LIGHT = "#ECE7DF"
HEX_MARBLE_VEIN = "#736D65"
HEX_SOFA_LINEN = "#918375"
HEX_RUG_BOUCLE = "#D8CFC0"
HEX_TRAVERTINE = "#C9BDA8"
HEX_CHARCOAL = "#1A1E26"
HEX_CARBON = "#161A21"
HEX_TITANIUM = "#BCC5CE"
HEX_BRASS = "#B89146"
HEX_FOLIAGE = "#3F5839"
HEX_TERRACOTTA_POT = "#A65B3F"
HEX_MUG = "#D9442A"
HEX_COFFEE = "#160D08"
HEX_CYAN = "#00D8F5"
HEX_AMBER = "#FF921F"
HEX_GOLD = "#F5B718"
HEX_EMERALD = "#10B981"


def srgb_channel_to_linear(c: float) -> float:
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def hex_to_rgba(hex_color: str, alpha: float = 1.0) -> tuple[float, float, float, float]:
    h = hex_color.lstrip("#")
    r = srgb_channel_to_linear(int(h[0:2], 16) / 255.0)
    g = srgb_channel_to_linear(int(h[2:4], 16) / 255.0)
    b = srgb_channel_to_linear(int(h[4:6], 16) / 255.0)
    return (r, g, b, alpha)


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def smoothstep(t: float) -> float:
    t = clamp(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_vec(a: Vector, b: Vector, t: float) -> Vector:
    return a.lerp(b, clamp(t, 0.0, 1.0))


def set_smooth_shading(mesh: bpy.types.Mesh, smooth: bool = True) -> None:
    if len(mesh.polygons) > 0:
        mesh.polygons.foreach_set("use_smooth", [smooth] * len(mesh.polygons))
    mesh.update()


def set_bsdf_input(bsdf: bpy.types.Node, name: str, value: Any) -> None:
    sock = bsdf.inputs.get(name)
    if sock is not None:
        sock.default_value = value


def get_or_create_collection(
    name: str, parent: bpy.types.Collection | None = None
) -> bpy.types.Collection:
    coll = bpy.data.collections.get(name)
    if coll is None:
        coll = bpy.data.collections.new(name)
        target_parent = parent if parent is not None else bpy.context.scene.collection
        target_parent.children.link(coll)
    return coll


def link_object(obj: bpy.types.Object, coll: bpy.types.Collection) -> bpy.types.Object:
    for existing in list(obj.users_collection):
        existing.objects.unlink(obj)
    coll.objects.link(obj)
    return obj


def set_object_visible(obj: bpy.types.Object, visible: bool) -> None:
    obj.hide_render = not visible
    obj.hide_viewport = not visible


def set_tree_visible(obj: bpy.types.Object, visible: bool) -> None:
    """Recursively toggle visibility on an object and all its children (Blender empties!)."""
    set_object_visible(obj, visible)
    for child in obj.children_recursive:
        set_object_visible(child, visible)


def create_empty(
    name: str,
    coll: bpy.types.Collection,
    parent: bpy.types.Object | None = None,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> bpy.types.Object:
    empty = bpy.data.objects.new(name, None)
    empty.location = location
    if parent is not None:
        empty.parent = parent
    return link_object(empty, coll)


def make_beveled_box(
    name: str,
    size: tuple[float, float, float],
    location: tuple[float, float, float],
    material: bpy.types.Material,
    coll: bpy.types.Collection,
    *,
    bevel: float = 0.015,
    segments: int = 2,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    smooth: bool = True,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_cube(bm, size=1.0)
    bmesh.ops.scale(bm, vec=Vector(size), verts=bm.verts)
    if bevel > 0.0:
        max_b = min(size) * 0.42
        bmesh.ops.bevel(
            bm,
            geom=list(bm.edges),
            offset=min(bevel, max_b),
            segments=segments,
            affect="EDGES",
            clamp_overlap=True,
        )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, smooth=smooth)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return link_object(obj, coll)


def make_cylinder(
    name: str,
    radius: float,
    depth: float,
    location: tuple[float, float, float],
    material: bpy.types.Material,
    coll: bpy.types.Collection,
    *,
    vertices: int = 24,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    bevel: float = 0.0,
    radius_top: float | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    r2 = radius if radius_top is None else radius_top
    bmesh.ops.create_cone(
        bm,
        cap_ends=True,
        cap_tris=False,
        segments=vertices,
        radius1=radius,
        radius2=r2,
        depth=depth,
    )
    if bevel > 0.0:
        sharp_edges = [e for e in bm.edges if e.calc_face_angle(0.0) > 0.65]
        if sharp_edges:
            bmesh.ops.bevel(
                bm,
                geom=sharp_edges,
                offset=min(bevel, min(radius, r2, depth) * 0.35),
                segments=2,
                affect="EDGES",
                clamp_overlap=True,
            )
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, smooth=True)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return link_object(obj, coll)


def make_uv_sphere(
    name: str,
    radius: float,
    location: tuple[float, float, float],
    material: bpy.types.Material,
    coll: bpy.types.Collection,
    *,
    scale: tuple[float, float, float] = (1.0, 1.0, 1.0),
    segments: int = 20,
    rings: int = 12,
    parent: bpy.types.Object | None = None,
) -> bpy.types.Object:
    bm = bmesh.new()
    bmesh.ops.create_uvsphere(bm, u_segments=segments, v_segments=rings, radius=radius)
    if scale != (1.0, 1.0, 1.0):
        bmesh.ops.scale(bm, vec=Vector(scale), verts=bm.verts)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, smooth=True)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return link_object(obj, coll)


def make_torus_mesh(
    name: str,
    major_r: float,
    minor_r: float,
    *,
    major_seg: int = 48,
    minor_seg: int = 10,
) -> bpy.types.Mesh:
    bm = bmesh.new()
    rings: list[list[bmesh.types.BMVert]] = []
    for i in range(major_seg):
        theta = (i / major_seg) * math.tau
        ct, st = math.cos(theta), math.sin(theta)
        ring: list[bmesh.types.BMVert] = []
        for j in range(minor_seg):
            phi = (j / minor_seg) * math.tau
            cp, sp = math.cos(phi), math.sin(phi)
            r = major_r + minor_r * cp
            ring.append(bm.verts.new((r * ct, r * st, minor_r * sp)))
        rings.append(ring)
    for i in range(major_seg):
        r0 = rings[i]
        r1 = rings[(i + 1) % major_seg]
        for j in range(minor_seg):
            jn = (j + 1) % minor_seg
            bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    set_smooth_shading(mesh, smooth=True)
    return mesh


def make_torus_object(
    name: str,
    major_r: float,
    minor_r: float,
    location: tuple[float, float, float],
    material: bpy.types.Material,
    coll: bpy.types.Collection,
    *,
    rotation: tuple[float, float, float] = (0.0, 0.0, 0.0),
    parent: bpy.types.Object | None = None,
    major_seg: int = 48,
    minor_seg: int = 10,
) -> bpy.types.Object:
    mesh = make_torus_mesh(name, major_r, minor_r, major_seg=major_seg, minor_seg=minor_seg)
    obj = bpy.data.objects.new(name, mesh)
    obj.location = location
    obj.rotation_euler = Euler(rotation, "XYZ")
    obj.data.materials.append(material)
    if parent is not None:
        obj.parent = parent
    return link_object(obj, coll)


# ---------------------------------------------------------------------------
# Materials (Blender 5.3.1: never call mat.use_nodes = True)
# ---------------------------------------------------------------------------


def _new_material(name: str) -> tuple[bpy.types.Material, bpy.types.NodeTree, bpy.types.Node]:
    mat = bpy.data.materials.new(name=name)
    tree = mat.node_tree
    bsdf = next(n for n in tree.nodes if n.bl_idname == "ShaderNodeBsdfPrincipled")
    return mat, tree, bsdf


def make_simple_pbr(
    name: str,
    hex_color: str,
    *,
    metallic: float = 0.0,
    roughness: float = 0.5,
    coat_weight: float = 0.0,
    coat_roughness: float = 0.08,
    sheen_weight: float = 0.0,
    sheen_roughness: float = 0.45,
    specular: float = 0.5,
    emission_hex: str | None = None,
    emission_strength: float = 0.0,
    alpha: float = 1.0,
) -> bpy.types.Material:
    mat, _tree, bsdf = _new_material(name)
    set_bsdf_input(bsdf, "Base Color", hex_to_rgba(hex_color, 1.0))
    set_bsdf_input(bsdf, "Metallic", metallic)
    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "Specular IOR Level", specular)
    set_bsdf_input(bsdf, "Coat Weight", coat_weight)
    set_bsdf_input(bsdf, "Coat Roughness", coat_roughness)
    set_bsdf_input(bsdf, "Sheen Weight", sheen_weight)
    set_bsdf_input(bsdf, "Sheen Roughness", sheen_roughness)
    set_bsdf_input(bsdf, "Alpha", alpha)
    if emission_hex is not None and emission_strength > 0.0:
        set_bsdf_input(bsdf, "Emission Color", hex_to_rgba(emission_hex, 1.0))
        set_bsdf_input(bsdf, "Emission Strength", emission_strength)
    return mat


def make_emission_material(
    name: str,
    hex_color: str,
    strength: float,
    *,
    alpha: float = 1.0,
) -> bpy.types.Material:
    """Create an emission-driven Principled BSDF that supports runtime fade via Alpha/Strength."""
    mat, _tree, bsdf = _new_material(name)
    color = hex_to_rgba(hex_color, 1.0)
    set_bsdf_input(bsdf, "Base Color", color)
    set_bsdf_input(bsdf, "Roughness", 0.25)
    set_bsdf_input(bsdf, "Emission Color", color)
    set_bsdf_input(bsdf, "Emission Strength", strength)
    set_bsdf_input(bsdf, "Alpha", alpha)
    return mat


def make_oak_floor_material() -> bpy.types.Material:
    """Procedural wide-plank warm European oak floor with grain, plank variance & micro-grooves."""
    mat, tree, bsdf = _new_material("Mat_Oak_Floor")
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.0, 1.0, 1.0)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    # Brick texture defines plank layout (long planks running along X).
    brick = nodes.new("ShaderNodeTexBrick")
    brick.offset = 0.43
    brick.offset_frequency = 2
    brick.inputs["Scale"].default_value = 1.35
    brick.inputs["Brick Width"].default_value = 2.10
    brick.inputs["Row Height"].default_value = 0.245
    brick.inputs["Mortar Size"].default_value = 0.008
    brick.inputs["Mortar Smooth"].default_value = 0.35
    brick.inputs["Color1"].default_value = hex_to_rgba("#A37348")
    brick.inputs["Color2"].default_value = hex_to_rgba("#825835")
    brick.inputs["Mortar"].default_value = hex_to_rgba("#382618")
    links.new(mapping.outputs["Vector"], brick.inputs["Vector"])

    # Stretched noise for natural wood grain fibers.
    grain_map = nodes.new("ShaderNodeMapping")
    grain_map.inputs["Scale"].default_value = (1.4, 22.0, 4.0)
    links.new(tex_coord.outputs["Object"], grain_map.inputs["Vector"])

    grain_noise = nodes.new("ShaderNodeTexNoise")
    grain_noise.inputs["Scale"].default_value = 3.2
    grain_noise.inputs["Detail"].default_value = 8.0
    grain_noise.inputs["Roughness"].default_value = 0.62
    grain_noise.inputs["Distortion"].default_value = 1.15
    links.new(grain_map.outputs["Vector"], grain_noise.inputs["Vector"])

    grain_ramp = nodes.new("ShaderNodeValToRGB")
    grain_ramp.color_ramp.elements[0].position = 0.25
    grain_ramp.color_ramp.elements[0].color = (0.78, 0.72, 0.65, 1.0)
    grain_ramp.color_ramp.elements[1].position = 0.78
    grain_ramp.color_ramp.elements[1].color = (1.08, 1.04, 0.99, 1.0)
    links.new(grain_noise.outputs["Fac"], grain_ramp.inputs["Fac"])

    mix_color = nodes.new("ShaderNodeMix")
    mix_color.data_type = "RGBA"
    mix_color.blend_type = "MULTIPLY"
    mix_color.inputs["Factor"].default_value = 0.68
    links.new(brick.outputs["Color"], mix_color.inputs[6])
    links.new(grain_ramp.outputs["Color"], mix_color.inputs[7])
    links.new(mix_color.outputs[2], bsdf.inputs["Base Color"])

    # Roughness variation between satin oak finish and matte grain pores.
    rough_map = nodes.new("ShaderNodeMapRange")
    rough_map.inputs["From Min"].default_value = 0.2
    rough_map.inputs["From Max"].default_value = 0.85
    rough_map.inputs["To Min"].default_value = 0.22
    rough_map.inputs["To Max"].default_value = 0.42
    links.new(grain_noise.outputs["Fac"], rough_map.inputs["Value"])
    links.new(rough_map.outputs["Result"], bsdf.inputs["Roughness"])

    set_bsdf_input(bsdf, "Coat Weight", 0.18)
    set_bsdf_input(bsdf, "Coat Roughness", 0.28)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.52)

    # Combine plank seams + wood grain into subtle bump.
    bump_grain = nodes.new("ShaderNodeBump")
    bump_grain.inputs["Strength"].default_value = 0.06
    bump_grain.inputs["Distance"].default_value = 0.002
    links.new(grain_noise.outputs["Fac"], bump_grain.inputs["Height"])

    bump_seam = nodes.new("ShaderNodeBump")
    bump_seam.inputs["Strength"].default_value = 0.22
    bump_seam.inputs["Distance"].default_value = 0.004
    bump_seam.invert = True
    links.new(brick.outputs["Fac"], bump_seam.inputs["Height"])
    links.new(bump_grain.outputs["Normal"], bump_seam.inputs["Normal"])
    links.new(bump_seam.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_plaster_material(
    name: str = "Mat_Plaster", hex_color: str = HEX_PLASTER
) -> bpy.types.Material:
    mat, tree, bsdf = _new_material(name)
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 9.0
    noise.inputs["Detail"].default_value = 6.0
    noise.inputs["Roughness"].default_value = 0.65
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    base = hex_to_rgba(hex_color)
    ramp.color_ramp.elements[0].position = 0.2
    ramp.color_ramp.elements[0].color = (base[0] * 0.94, base[1] * 0.94, base[2] * 0.93, 1.0)
    ramp.color_ramp.elements[1].position = 0.85
    ramp.color_ramp.elements[1].color = (
        min(base[0] * 1.04, 1.0),
        min(base[1] * 1.04, 1.0),
        min(base[2] * 1.03, 1.0),
        1.0,
    )
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    set_bsdf_input(bsdf, "Roughness", 0.86)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.30)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.045
    bump.inputs["Distance"].default_value = 0.002
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_marble_material() -> bpy.types.Material:
    """Calacatta marble with organic diagonal warm-grey veining and satin polish."""
    mat, tree, bsdf = _new_material("Mat_Calacatta_Marble")
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Rotation"].default_value = (0.0, 0.0, 0.42)
    mapping.inputs["Scale"].default_value = (0.9, 1.35, 1.0)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 2.6
    noise.inputs["Detail"].default_value = 9.0
    noise.inputs["Roughness"].default_value = 0.58
    noise.inputs["Distortion"].default_value = 1.8
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "BANDS"
    wave.bands_direction = "DIAGONAL"
    wave.inputs["Scale"].default_value = 1.4
    wave.inputs["Distortion"].default_value = 9.5
    wave.inputs["Detail"].default_value = 6.0
    wave.inputs["Detail Scale"].default_value = 2.0
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = hex_to_rgba("#9E968A")
    e_mid = ramp.color_ramp.elements.new(0.14)
    e_mid.color = hex_to_rgba("#DDD7CE")
    ramp.color_ramp.elements[1].position = 0.48
    ramp.color_ramp.elements[1].color = hex_to_rgba(HEX_MARBLE_LIGHT)
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    set_bsdf_input(bsdf, "Roughness", 0.14)
    set_bsdf_input(bsdf, "Coat Weight", 0.58)
    set_bsdf_input(bsdf, "Coat Roughness", 0.07)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.56)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.015
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_walnut_material(
    name: str = "Mat_Walnut", base_hex: str = HEX_WALNUT
) -> bpy.types.Material:
    mat, tree, bsdf = _new_material(name)
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.6, 14.0, 2.8)
    links.new(tex_coord.outputs["Object"], mapping.inputs["Vector"])

    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = 3.8
    noise.inputs["Detail"].default_value = 7.0
    noise.inputs["Distortion"].default_value = 1.4
    links.new(mapping.outputs["Vector"], noise.inputs["Vector"])

    base = hex_to_rgba(base_hex)
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base[0] * 0.68, base[1] * 0.65, base[2] * 0.62, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (
        min(base[0] * 1.28, 1.0),
        min(base[1] * 1.24, 1.0),
        min(base[2] * 1.20, 1.0),
        1.0,
    )
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    set_bsdf_input(bsdf, "Roughness", 0.34)
    set_bsdf_input(bsdf, "Coat Weight", 0.22)
    set_bsdf_input(bsdf, "Coat Roughness", 0.22)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.05
    bump.inputs["Distance"].default_value = 0.002
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_fabric_material(
    name: str, hex_color: str, *, roughness: float = 0.88, scale: float = 38.0
) -> bpy.types.Material:
    mat, tree, bsdf = _new_material(name)
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    noise = nodes.new("ShaderNodeTexNoise")
    noise.inputs["Scale"].default_value = scale
    noise.inputs["Detail"].default_value = 6.0
    links.new(tex_coord.outputs["Object"], noise.inputs["Vector"])

    base = hex_to_rgba(hex_color)
    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.25
    ramp.color_ramp.elements[0].color = (base[0] * 0.85, base[1] * 0.85, base[2] * 0.85, 1.0)
    ramp.color_ramp.elements[1].position = 0.78
    ramp.color_ramp.elements[1].color = (
        min(base[0] * 1.12, 1.0),
        min(base[1] * 1.12, 1.0),
        min(base[2] * 1.12, 1.0),
        1.0,
    )
    links.new(noise.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])

    set_bsdf_input(bsdf, "Roughness", roughness)
    set_bsdf_input(bsdf, "Sheen Weight", 0.65)
    set_bsdf_input(bsdf, "Sheen Roughness", 0.42)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.25)

    bump = nodes.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.08
    bump.inputs["Distance"].default_value = 0.002
    links.new(noise.outputs["Fac"], bump.inputs["Height"])
    links.new(bump.outputs["Normal"], bsdf.inputs["Normal"])
    return mat


def make_monitor_screen_material() -> bpy.types.Material:
    """Subtle cool gradient wallpaper for the curved ultrawide monitor."""
    mat, tree, bsdf = _new_material("Mat_Monitor_Screen")
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    grad = nodes.new("ShaderNodeTexGradient")
    grad.gradient_type = "DIAGONAL"
    links.new(tex_coord.outputs["Generated"], grad.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = hex_to_rgba("#0E1B2E")
    e_mid = ramp.color_ramp.elements.new(0.55)
    e_mid.color = hex_to_rgba("#1A4E6E")
    ramp.color_ramp.elements[1].position = 0.92
    ramp.color_ramp.elements[1].color = hex_to_rgba("#29B6C8")
    links.new(grad.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Emission Color"])

    set_bsdf_input(bsdf, "Emission Strength", 1.8)
    set_bsdf_input(bsdf, "Roughness", 0.08)
    set_bsdf_input(bsdf, "Coat Weight", 0.85)
    set_bsdf_input(bsdf, "Coat Roughness", 0.04)
    return mat


def make_window_glass_material() -> bpy.types.Material:
    mat, _tree, bsdf = _new_material("Mat_Window_Glass")
    set_bsdf_input(bsdf, "Base Color", (0.94, 0.97, 1.0, 1.0))
    set_bsdf_input(bsdf, "Roughness", 0.04)
    set_bsdf_input(bsdf, "IOR", 1.48)
    set_bsdf_input(bsdf, "Specular IOR Level", 0.65)
    set_bsdf_input(bsdf, "Alpha", 0.14)
    return mat


def make_art_canvas_material(
    name: str, hex_a: str, hex_b: str, hex_accent: str
) -> bpy.types.Material:
    """Modern minimalist organic abstract canvas shader (works cleanly in XZ wall plane)."""
    mat, tree, bsdf = _new_material(name)
    nodes = tree.nodes
    links = tree.links

    tex_coord = nodes.new("ShaderNodeTexCoord")
    mapping = nodes.new("ShaderNodeMapping")
    mapping.inputs["Scale"].default_value = (1.35, 1.0, 1.15)
    mapping.inputs["Location"].default_value = (0.18, 0.0, -0.10)
    links.new(tex_coord.outputs["Generated"], mapping.inputs["Vector"])

    wave = nodes.new("ShaderNodeTexWave")
    wave.wave_type = "RINGS"
    wave.rings_direction = "Y"
    wave.inputs["Scale"].default_value = 0.42
    wave.inputs["Distortion"].default_value = 2.6
    wave.inputs["Detail"].default_value = 2.0
    links.new(mapping.outputs["Vector"], wave.inputs["Vector"])

    ramp = nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.08
    ramp.color_ramp.elements[0].color = hex_to_rgba(hex_a)
    e_mid = ramp.color_ramp.elements.new(0.46)
    e_mid.color = hex_to_rgba(hex_b)
    ramp.color_ramp.elements[1].position = 0.80
    ramp.color_ramp.elements[1].color = hex_to_rgba(hex_accent)
    links.new(wave.outputs["Fac"], ramp.inputs["Fac"])
    links.new(ramp.outputs["Color"], bsdf.inputs["Base Color"])
    set_bsdf_input(bsdf, "Roughness", 0.86)
    return mat


@dataclass
class MaterialPalette:
    oak_floor: bpy.types.Material
    oak_furn: bpy.types.Material
    walnut: bpy.types.Material
    plaster: bpy.types.Material
    plaster_trim: bpy.types.Material
    bronze: bpy.types.Material
    marble: bpy.types.Material
    sofa_linen: bpy.types.Material
    rug_boucle: bpy.types.Material
    travertine: bpy.types.Material
    charcoal: bpy.types.Material
    carbon: bpy.types.Material
    titanium: bpy.types.Material
    brass: bpy.types.Material
    smoked_glass: bpy.types.Material
    window_glass: bpy.types.Material
    foliage: bpy.types.Material
    pot: bpy.types.Material
    mug: bpy.types.Material
    coffee: bpy.types.Material
    monitor: bpy.types.Material
    lamp_shade: bpy.types.Material
    lamp_glow: bpy.types.Material
    ceramic_cream: bpy.types.Material
    ceramic_sage: bpy.types.Material
    book_colors: list[bpy.types.Material]
    visor: bpy.types.Material
    visor_bsdf: bpy.types.Node
    accent_led: bpy.types.Material
    accent_led_bsdf: bpy.types.Node
    mem_node: bpy.types.Material
    mem_node_mug: bpy.types.Material
    mem_node_update: bpy.types.Material
    trail_cyan: bpy.types.Material
    arc_bead: bpy.types.Material
    arc_bead_bsdf: bpy.types.Node
    mug_halo: bpy.types.Material
    mug_halo_bsdf: bpy.types.Node


def build_palette() -> MaterialPalette:
    visor_mat, _vt, visor_bsdf = _new_material("Mat_Robot_Visor")
    set_bsdf_input(visor_bsdf, "Base Color", hex_to_rgba(HEX_CYAN))
    set_bsdf_input(visor_bsdf, "Roughness", 0.15)
    set_bsdf_input(visor_bsdf, "Emission Color", hex_to_rgba(HEX_CYAN))
    set_bsdf_input(visor_bsdf, "Emission Strength", 7.8)

    accent_mat, _at, accent_bsdf = _new_material("Mat_Robot_Accent_LED")
    set_bsdf_input(accent_bsdf, "Base Color", hex_to_rgba(HEX_CYAN))
    set_bsdf_input(accent_bsdf, "Roughness", 0.2)
    set_bsdf_input(accent_bsdf, "Emission Color", hex_to_rgba(HEX_CYAN))
    set_bsdf_input(accent_bsdf, "Emission Strength", 4.8)

    arc_mat, _art, arc_bsdf = _new_material("Mat_Mug_Arc_Bead")
    set_bsdf_input(arc_bsdf, "Base Color", hex_to_rgba("#F27858"))
    set_bsdf_input(arc_bsdf, "Roughness", 0.2)
    set_bsdf_input(arc_bsdf, "Emission Color", hex_to_rgba("#FF9B6B"))
    set_bsdf_input(arc_bsdf, "Emission Strength", 3.6)

    halo_mat, _ht, halo_bsdf = _new_material("Mat_Mug_Halo")
    set_bsdf_input(halo_bsdf, "Base Color", hex_to_rgba(HEX_GOLD))
    set_bsdf_input(halo_bsdf, "Roughness", 0.2)
    set_bsdf_input(halo_bsdf, "Emission Color", hex_to_rgba(HEX_GOLD))
    set_bsdf_input(halo_bsdf, "Emission Strength", 0.0)
    set_bsdf_input(halo_bsdf, "Alpha", 0.0)

    return MaterialPalette(
        oak_floor=make_oak_floor_material(),
        oak_furn=make_walnut_material("Mat_Oak_Furn", HEX_OAK),
        walnut=make_walnut_material("Mat_Walnut", HEX_WALNUT),
        plaster=make_plaster_material("Mat_Plaster", HEX_PLASTER),
        plaster_trim=make_plaster_material("Mat_Plaster_Trim", HEX_PLASTER_TRIM),
        bronze=make_simple_pbr("Mat_Bronze", HEX_BRONZE, metallic=0.82, roughness=0.34),
        marble=make_marble_material(),
        sofa_linen=make_fabric_material(
            "Mat_Sofa_Linen", HEX_SOFA_LINEN, roughness=0.90, scale=45.0
        ),
        rug_boucle=make_fabric_material(
            "Mat_Rug_Boucle", HEX_RUG_BOUCLE, roughness=0.94, scale=75.0
        ),
        travertine=make_plaster_material("Mat_Travertine", HEX_TRAVERTINE),
        charcoal=make_simple_pbr("Mat_Charcoal", HEX_CHARCOAL, metallic=0.15, roughness=0.45),
        carbon=make_simple_pbr("Mat_Carbon", HEX_CARBON, metallic=0.38, roughness=0.42),
        titanium=make_simple_pbr(
            "Mat_Titanium",
            HEX_TITANIUM,
            metallic=0.76,
            roughness=0.26,
            coat_weight=0.22,
            coat_roughness=0.18,
        ),
        brass=make_simple_pbr("Mat_Brass", HEX_BRASS, metallic=0.92, roughness=0.26),
        smoked_glass=make_simple_pbr(
            "Mat_Smoked_Glass",
            "#0A0D12",
            metallic=0.05,
            roughness=0.05,
            coat_weight=1.0,
            coat_roughness=0.03,
            specular=0.85,
        ),
        window_glass=make_window_glass_material(),
        foliage=make_simple_pbr("Mat_Foliage", HEX_FOLIAGE, roughness=0.82, specular=0.14),
        pot=make_plaster_material("Mat_Pot", HEX_TERRACOTTA_POT),
        mug=make_simple_pbr(
            "Mat_Terracotta_Mug",
            HEX_MUG,
            roughness=0.13,
            coat_weight=0.88,
            coat_roughness=0.06,
            specular=0.62,
        ),
        coffee=make_simple_pbr(
            "Mat_Coffee",
            HEX_COFFEE,
            roughness=0.05,
            coat_weight=0.9,
            coat_roughness=0.04,
        ),
        monitor=make_monitor_screen_material(),
        lamp_shade=make_simple_pbr("Mat_Lamp_Shade", "#EDE6DB", roughness=0.68),
        lamp_glow=make_emission_material("Mat_Lamp_Glow", "#FFD39B", 6.2),
        ceramic_cream=make_simple_pbr(
            "Mat_Ceramic_Cream", "#EAE2D4", roughness=0.28, coat_weight=0.45, coat_roughness=0.16
        ),
        ceramic_sage=make_simple_pbr(
            "Mat_Ceramic_Sage", "#8FA08D", roughness=0.32, coat_weight=0.4, coat_roughness=0.18
        ),
        book_colors=[
            make_simple_pbr("Mat_Book_Slate", "#4A5A6A", roughness=0.72),
            make_simple_pbr("Mat_Book_Sand", "#C8B8A2", roughness=0.74),
            make_simple_pbr("Mat_Book_Rust", "#9E4D3B", roughness=0.70),
            make_simple_pbr("Mat_Book_Forest", "#3E5449", roughness=0.72),
            make_simple_pbr("Mat_Book_Charcoal", "#2B3038", roughness=0.70),
        ],
        visor=visor_mat,
        visor_bsdf=visor_bsdf,
        accent_led=accent_mat,
        accent_led_bsdf=accent_bsdf,
        mem_node=make_emission_material("Mat_Mem_Node", HEX_CYAN, 3.2),
        mem_node_mug=make_emission_material("Mat_Mem_Node_Mug", HEX_GOLD, 5.2),
        mem_node_update=make_emission_material("Mat_Mem_Node_Update", "#29E3B8", 4.6),
        trail_cyan=make_emission_material("Mat_Trail_Cyan", HEX_CYAN, 2.2),
        arc_bead=arc_mat,
        arc_bead_bsdf=arc_bsdf,
        mug_halo=halo_mat,
        mug_halo_bsdf=halo_bsdf,
    )


# ---------------------------------------------------------------------------
# Hero Prop: Lathe-revolved hollow terracotta ceramic mug with rolled rim & D-handle
# ---------------------------------------------------------------------------


def build_terracotta_mug(pal: MaterialPalette, coll: bpy.types.Collection) -> bpy.types.Object:
    """Create the hollow glazed terracotta mug centered at local (0, 0, 0)."""
    root = create_empty("Hero_Terracotta_Mug", coll)

    # Outer -> rolled rim -> hollow inner cavity profile (radius, z).
    profile: list[tuple[float, float]] = [
        (0.0, -MUG_HALF_H),
        (MUG_BASE_R - 0.005, -MUG_HALF_H),
        (MUG_BASE_R, -MUG_HALF_H + 0.003),
        (MUG_BASE_R + 0.001, -MUG_HALF_H + 0.011),
        (MUG_OUTER_R - 0.002, -MUG_HALF_H + 0.030),
        (MUG_OUTER_R, -MUG_HALF_H + 0.068),
        (MUG_OUTER_R + 0.001, MUG_HALF_H - 0.018),
        (MUG_OUTER_R + 0.003, MUG_HALF_H - 0.006),
        (MUG_OUTER_R + 0.001, MUG_HALF_H - 0.001),
        (MUG_OUTER_R - 0.0025, MUG_HALF_H),
        (MUG_OUTER_R - MUG_WALL_T, MUG_HALF_H - 0.002),
        (MUG_OUTER_R - MUG_WALL_T - 0.001, MUG_HALF_H - 0.012),
        (MUG_OUTER_R - MUG_WALL_T - 0.002, -MUG_HALF_H + 0.022),
        (MUG_BASE_R - MUG_WALL_T - 0.004, -MUG_HALF_H + 0.014),
        (0.0, -MUG_HALF_H + 0.013),
    ]

    bm = bmesh.new()
    segs = 44
    rings: list[list[bmesh.types.BMVert]] = []
    bottom_center = bm.verts.new((0.0, 0.0, profile[0][1]))
    inner_center = bm.verts.new((0.0, 0.0, profile[-1][1]))

    for r, z in profile[1:-1]:
        ring = [
            bm.verts.new((r * math.cos(i / segs * math.tau), r * math.sin(i / segs * math.tau), z))
            for i in range(segs)
        ]
        rings.append(ring)

    for i in range(segs):
        inext = (i + 1) % segs
        bm.faces.new((bottom_center, rings[0][inext], rings[0][i]))
        for k in range(len(rings) - 1):
            bm.faces.new((rings[k][i], rings[k][inext], rings[k + 1][inext], rings[k + 1][i]))
        bm.faces.new((rings[-1][i], rings[-1][inext], inner_center))

    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    body_mesh = bpy.data.meshes.new("Mug_Body_Mesh")
    bm.to_mesh(body_mesh)
    bm.free()
    set_smooth_shading(body_mesh, True)
    body = bpy.data.objects.new("Mug_Body", body_mesh)
    body.data.materials.append(pal.mug)
    body.parent = root
    link_object(body, coll)

    # Curved D-handle swept along a smooth bezier-like arc on +X.
    bm_h = bmesh.new()
    path_steps = 22
    tube_segs = 14
    tube_r = 0.0085
    h_rings: list[list[bmesh.types.BMVert]] = []
    for s in range(path_steps + 1):
        t = s / path_steps
        ang = lerp(-math.pi * 0.46, math.pi * 0.46, t)
        cx = MUG_OUTER_R - 0.004 + math.cos(ang) * 0.036
        cz = math.sin(ang) * 0.041
        # Tangent in XZ plane.
        tx = -math.sin(ang) * 0.036
        tz = math.cos(ang) * 0.041
        tangent = Vector((tx, 0.0, tz)).normalized()
        normal_x = Vector((tangent.z, 0.0, -tangent.x)).normalized()
        normal_y = Vector((0.0, 1.0, 0.0))
        ring = []
        for j in range(tube_segs):
            phi = (j / tube_segs) * math.tau
            # Slightly flattened oval cross-section like a real ceramic handle.
            pt = (
                Vector((cx, 0.0, cz))
                + normal_x * (math.cos(phi) * tube_r * 0.85)
                + normal_y * (math.sin(phi) * tube_r * 1.18)
            )
            ring.append(bm_h.verts.new(pt))
        h_rings.append(ring)

    for s in range(path_steps):
        r0, r1 = h_rings[s], h_rings[s + 1]
        for j in range(tube_segs):
            jn = (j + 1) % tube_segs
            bm_h.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
    bmesh.ops.recalc_face_normals(bm_h, faces=bm_h.faces)
    handle_mesh = bpy.data.meshes.new("Mug_Handle_Mesh")
    bm_h.to_mesh(handle_mesh)
    bm_h.free()
    set_smooth_shading(handle_mesh, True)
    handle = bpy.data.objects.new("Mug_Handle", handle_mesh)
    handle.data.materials.append(pal.mug)
    handle.parent = root
    link_object(handle, coll)

    # Dark glossy espresso meniscus inside.
    make_cylinder(
        "Mug_Coffee",
        MUG_OUTER_R - MUG_WALL_T - 0.0025,
        0.004,
        (0.0, 0.0, MUG_HALF_H - 0.026),
        pal.coffee,
        coll,
        vertices=36,
        parent=root,
    )

    return root


# ---------------------------------------------------------------------------
# Architectural Loft & Procedural Furniture
# ---------------------------------------------------------------------------


def _build_loft_shell(
    loft_size: tuple[float, float, float],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    lx, ly, lz = loft_size
    wall_t = 0.22

    # Warm oak plank floor + understated architectural plinth slab beneath it.
    make_beveled_box(
        "Loft_Floor_Oak",
        (lx + 0.44, ly + 0.44, 0.06),
        (lx * 0.5, ly * 0.5, -0.03),
        pal.oak_floor,
        coll,
        bevel=0.006,
        segments=1,
        smooth=False,
    )
    make_beveled_box(
        "Loft_Plinth",
        (lx + 0.62, ly + 0.62, 0.16),
        (lx * 0.5, ly * 0.5, -0.14),
        pal.charcoal,
        coll,
        bevel=0.012,
        segments=2,
    )
    # Matte dark-slate studio infinity ground below cutaway plinth (matches editorial HUD).
    studio_mat = make_simple_pbr("Mat_Studio_Ground", "#1F2630", roughness=0.92, specular=0.14)
    make_beveled_box(
        "Studio_Ground_Plane",
        (420.0, 420.0, 0.10),
        (lx * 0.5, ly * 0.5, -0.27),
        studio_mat,
        coll,
        bevel=0.0,
        smooth=False,
    )

    # North wall (full height).
    make_beveled_box(
        "Wall_North",
        (lx + 2.0 * wall_t, wall_t, lz),
        (lx * 0.5, ly + wall_t * 0.5, lz * 0.5),
        pal.plaster,
        coll,
        bevel=0.008,
        segments=1,
        smooth=False,
    )
    make_beveled_box(
        "Baseboard_North",
        (lx, 0.028, 0.12),
        (lx * 0.5, ly - 0.014, 0.06),
        pal.oak_furn,
        coll,
        bevel=0.004,
        segments=1,
    )

    # West wall with large floor-to-ceiling loft window (Y in [0.95, 7.05], Z in [0.22, 2.94]).
    win_y0, win_y1 = 0.95, 7.05
    win_z0, win_z1 = 0.22, 2.94
    make_beveled_box(
        "Wall_West_SouthPier",
        (wall_t, win_y0 + wall_t, lz),
        (-wall_t * 0.5, (win_y0 - wall_t) * 0.5, lz * 0.5),
        pal.plaster,
        coll,
        bevel=0.008,
        segments=1,
        smooth=False,
    )
    make_beveled_box(
        "Wall_West_NorthPier",
        (wall_t, (ly - win_y1) + wall_t, lz),
        (-wall_t * 0.5, win_y1 + (ly - win_y1 + wall_t) * 0.5, lz * 0.5),
        pal.plaster,
        coll,
        bevel=0.008,
        segments=1,
        smooth=False,
    )
    make_beveled_box(
        "Wall_West_Sill",
        (wall_t, win_y1 - win_y0, win_z0),
        (-wall_t * 0.5, (win_y0 + win_y1) * 0.5, win_z0 * 0.5),
        pal.plaster,
        coll,
        bevel=0.006,
        segments=1,
        smooth=False,
    )
    make_beveled_box(
        "Wall_West_Header",
        (wall_t, win_y1 - win_y0, lz - win_z1),
        (-wall_t * 0.5, (win_y0 + win_y1) * 0.5, (lz + win_z1) * 0.5),
        pal.plaster,
        coll,
        bevel=0.006,
        segments=1,
        smooth=False,
    )

    # Anodized bronze window perimeter frame & mullions.
    frame_d = 0.14
    frame_w = 0.055
    win_h = win_z1 - win_z0
    win_span = win_y1 - win_y0
    win_cy = (win_y0 + win_y1) * 0.5
    win_cz = (win_z0 + win_z1) * 0.5
    make_beveled_box(
        "Window_SillCap",
        (wall_t + 0.05, win_span + 0.04, 0.032),
        (-wall_t * 0.45, win_cy, win_z0 + 0.016),
        pal.bronze,
        coll,
        bevel=0.004,
    )
    make_beveled_box(
        "Window_TopFrame",
        (frame_d, win_span, frame_w),
        (-wall_t * 0.5, win_cy, win_z1 - frame_w * 0.5),
        pal.bronze,
        coll,
        bevel=0.004,
    )
    for idx in range(5):
        my = lerp(win_y0, win_y1, idx / 4.0)
        make_beveled_box(
            f"Window_Mullion_{idx}",
            (frame_d, 0.048, win_h),
            (-wall_t * 0.5, my, win_cz),
            pal.bronze,
            coll,
            bevel=0.004,
        )
    # Upper horizontal transom bar.
    make_beveled_box(
        "Window_Transom",
        (frame_d, win_span, 0.042),
        (-wall_t * 0.5, win_cy, 2.26),
        pal.bronze,
        coll,
        bevel=0.004,
    )

    # Clear architectural window glass with shadow disabled so sunlight floods cleanly.
    glass = make_beveled_box(
        "Window_Glass",
        (0.014, win_span - 0.04, win_h - 0.06),
        (-wall_t * 0.5, win_cy, win_cz),
        pal.window_glass,
        coll,
        bevel=0.0,
        smooth=False,
    )
    glass.visible_shadow = False

    # Low architectural cutaway curbs along South & East edges (never clips camera).
    curb_h = 0.16
    make_beveled_box(
        "Cutaway_South_Curb",
        (lx + 2.0 * wall_t, wall_t, curb_h),
        (lx * 0.5, -wall_t * 0.5, curb_h * 0.5),
        pal.plaster_trim,
        coll,
        bevel=0.008,
        segments=1,
    )
    make_beveled_box(
        "Cutaway_South_Cap",
        (lx + 2.0 * wall_t, wall_t + 0.02, 0.022),
        (lx * 0.5, -wall_t * 0.5, curb_h + 0.011),
        pal.bronze,
        coll,
        bevel=0.004,
        segments=1,
    )
    make_beveled_box(
        "Cutaway_East_Curb",
        (wall_t, ly + 2.0 * wall_t, curb_h),
        (lx + wall_t * 0.5, ly * 0.5, curb_h * 0.5),
        pal.plaster_trim,
        coll,
        bevel=0.008,
        segments=1,
    )
    make_beveled_box(
        "Cutaway_East_Cap",
        (wall_t + 0.02, ly + 2.0 * wall_t, 0.022),
        (lx + wall_t * 0.5, ly * 0.5, curb_h + 0.011),
        pal.bronze,
        coll,
        bevel=0.004,
        segments=1,
    )

    # Subtle exterior ledge outside the West window for grounded context.
    make_beveled_box(
        "Exterior_Terrace",
        (1.5, ly + 1.2, 0.14),
        (-0.96, ly * 0.5, -0.09),
        pal.travertine,
        coll,
        bevel=0.01,
        segments=1,
    )
    # Two minimalist oak ceiling fascia beams framing the open top of the cutaway loft.
    make_beveled_box(
        "Soffit_North",
        (lx + 2.0 * wall_t, 0.28, 0.18),
        (lx * 0.5, ly - 0.04, lz - 0.09),
        pal.plaster_trim,
        coll,
        bevel=0.008,
        segments=1,
    )
    make_beveled_box(
        "Soffit_West",
        (0.28, ly + 2.0 * wall_t, 0.18),
        (0.04, ly * 0.5, lz - 0.09),
        pal.plaster_trim,
        coll,
        bevel=0.008,
        segments=1,
    )


def _lookup_furniture(
    furniture: list[dict[str, Any]],
    room: str,
    ftype: str,
    fallback_center: tuple[float, float, float],
    fallback_size: tuple[float, float, float],
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    for item in furniture:
        if item.get("room") == room and (
            ftype in str(item.get("type", "")).lower() or ftype in str(item.get("name", "")).lower()
        ):
            c = item.get("center", fallback_center)
            s = item.get("size", fallback_size)
            return (float(c[0]), float(c[1]), float(c[2])), (float(s[0]), float(s[1]), float(s[2]))
    return fallback_center, fallback_size


def _build_planter(
    name: str,
    pos: tuple[float, float],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
    scale: float = 1.0,
) -> None:
    x, y = pos
    pot_h = 0.44 * scale
    make_cylinder(
        f"{name}_Pot",
        0.16 * scale,
        pot_h,
        (x, y, pot_h * 0.5),
        pal.pot,
        coll,
        radius_top=0.22 * scale,
        bevel=0.015,
    )
    make_cylinder(
        f"{name}_Soil",
        0.19 * scale,
        0.04 * scale,
        (x, y, pot_h - 0.03 * scale),
        pal.walnut,
        coll,
    )
    # Sculptural multi-stem olive/fiddle-leaf tree.
    make_cylinder(
        f"{name}_Trunk",
        0.022 * scale,
        0.92 * scale,
        (x, y, pot_h + 0.44 * scale),
        pal.walnut,
        coll,
        radius_top=0.012 * scale,
        rotation=(0.06, -0.05, 0.2),
    )
    canopy_pts = [
        (0.0, 0.0, 1.02, 0.24, 0.22, 0.16),
        (0.14, 0.11, 0.88, 0.19, 0.16, 0.13),
        (-0.14, 0.07, 0.92, 0.18, 0.19, 0.12),
        (0.06, -0.15, 0.96, 0.17, 0.17, 0.13),
        (-0.08, -0.08, 1.12, 0.16, 0.16, 0.11),
    ]
    for i, (dx, dy, dz, sx, sy, sz) in enumerate(canopy_pts):
        make_uv_sphere(
            f"{name}_LeafCluster_{i}",
            1.0,
            (x + dx * scale, y + dy * scale, pot_h + dz * scale),
            pal.foliage,
            coll,
            scale=(sx * scale, sy * scale, sz * scale),
            segments=16,
            rings=10,
        )


def _build_kitchen_island(
    furniture: list[dict[str, Any]],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    (cx, cy, _cz), (sx, sy, sz) = _lookup_furniture(
        furniture, "kitchen_island", "island", (2.6, 5.7, 0.46), (2.4, 1.0, 0.92)
    )
    top_t = 0.065
    base_h = sz - top_t

    # Waterfall Calacatta marble countertop + left/right slab legs.
    make_beveled_box(
        "Island_Top",
        (sx, sy, top_t),
        (cx, cy, sz - top_t * 0.5),
        pal.marble,
        coll,
        bevel=0.010,
        segments=3,
    )
    make_beveled_box(
        "Island_Waterfall_L",
        (top_t, sy, sz),
        (cx - sx * 0.5 + top_t * 0.5, cy, sz * 0.5),
        pal.marble,
        coll,
        bevel=0.008,
        segments=2,
    )
    make_beveled_box(
        "Island_Waterfall_R",
        (top_t, sy, sz),
        (cx + sx * 0.5 - top_t * 0.5, cy, sz * 0.5),
        pal.marble,
        coll,
        bevel=0.008,
        segments=2,
    )

    # Recessed dark walnut slatted cabinet core (flat shading avoids pillow specular).
    core_w = sx - 2.0 * top_t - 0.02
    make_beveled_box(
        "Island_Core",
        (core_w, sy - 0.24, base_h - 0.06),
        (cx, cy + 0.09, (base_h - 0.06) * 0.5 + 0.06),
        pal.charcoal,
        coll,
        bevel=0.006,
        smooth=False,
    )
    make_beveled_box(
        "Island_ToeKick",
        (core_w, sy - 0.30, 0.06),
        (cx, cy + 0.11, 0.03),
        pal.bronze,
        coll,
        bevel=0.004,
    )
    # Architectural walnut vertical slats across South facing side.
    slat_count = 24
    for i in range(slat_count):
        tx = lerp(cx - core_w * 0.47, cx + core_w * 0.47, i / (slat_count - 1))
        make_beveled_box(
            f"Island_Slat_{i}",
            (0.042, 0.032, base_h - 0.08),
            (tx, cy - (sy - 0.24) * 0.5 + 0.085, (base_h - 0.06) * 0.5 + 0.06),
            pal.walnut,
            coll,
            bevel=0.004,
            segments=1,
        )

    # Minimalist matte-black & leather bar stools along North side (matching trajectory.json).
    stool_items = [
        item
        for item in furniture
        if item.get("room") == "kitchen_island" and item.get("type") == "stool"
    ]
    stool_coords = (
        [(float(it["center"][0]), float(it["center"][1])) for it in stool_items]
        if stool_items
        else [(cx - 0.7, cy + 0.75), (cx, cy + 0.75), (cx + 0.7, cy + 0.75)]
    )
    for idx, (st_x, stool_y) in enumerate(stool_coords):
        seat_z = 0.64
        back_off = 0.14 if stool_y >= cy else -0.14
        make_cylinder(
            f"Stool_{idx}_Seat",
            0.165,
            0.045,
            (st_x, stool_y, seat_z),
            pal.charcoal,
            coll,
            bevel=0.014,
            vertices=24,
        )
        make_beveled_box(
            f"Stool_{idx}_Back",
            (0.28, 0.038, 0.14),
            (st_x, stool_y + back_off, seat_z + 0.14),
            pal.walnut,
            coll,
            bevel=0.010,
        )
        for lx_off, ly_off in [(-0.11, -0.10), (0.11, -0.10), (-0.11, 0.10), (0.11, 0.10)]:
            make_cylinder(
                f"Stool_{idx}_Leg_{lx_off:+.2f}_{ly_off:+.2f}",
                0.013,
                seat_z - 0.01,
                (st_x + lx_off, stool_y + ly_off, (seat_z - 0.01) * 0.5),
                pal.bronze,
                coll,
                vertices=10,
            )
        make_torus_object(
            f"Stool_{idx}_Footrest",
            0.145,
            0.008,
            (st_x, stool_y, 0.22),
            pal.brass,
            coll,
            major_seg=24,
            minor_seg=8,
        )

    # Minimalist espresso machine on the left side of the island (keeps mug perch clear!).
    (esp_x, esp_y, _), _ = _lookup_furniture(
        furniture,
        "kitchen_island",
        "espresso",
        (cx - 0.82, cy + 0.02, sz + 0.17),
        (0.32, 0.34, 0.34),
    )
    make_beveled_box(
        "Espresso_Body",
        (0.28, 0.32, 0.36),
        (esp_x, esp_y, sz + 0.18),
        pal.charcoal,
        coll,
        bevel=0.016,
    )
    make_beveled_box(
        "Espresso_Trim",
        (0.29, 0.04, 0.10),
        (esp_x, esp_y - 0.15, sz + 0.29),
        pal.titanium,
        coll,
        bevel=0.006,
    )
    make_beveled_box(
        "Espresso_Tray",
        (0.26, 0.14, 0.025),
        (esp_x, esp_y - 0.18, sz + 0.0125),
        pal.titanium,
        coll,
        bevel=0.004,
    )
    make_cylinder(
        "Espresso_Portafilter",
        0.013,
        0.13,
        (esp_x, esp_y - 0.24, sz + 0.19),
        pal.walnut,
        coll,
        rotation=(math.pi * 0.5, 0.0, 0.25),
    )

    # Sculptural cream ceramic fruit bowl near right side (away from mug perch (2.85, 5.65)).
    (bowl_x, bowl_y, _), _ = _lookup_furniture(
        furniture, "kitchen_island", "fruit", (cx + 0.78, cy + 0.02, sz + 0.07), (0.32, 0.32, 0.14)
    )
    make_cylinder(
        "Island_FruitBowl",
        0.11,
        0.085,
        (bowl_x, bowl_y, sz + 0.0425),
        pal.ceramic_cream,
        coll,
        radius_top=0.17,
        bevel=0.015,
    )
    for fi, (dx, dy, dz, r, mat) in enumerate(
        [
            (-0.04, 0.02, 0.085, 0.036, pal.ceramic_sage),
            (0.05, -0.02, 0.085, 0.034, pal.pot),
            (0.01, 0.04, 0.095, 0.032, pal.brass),
        ]
    ):
        make_uv_sphere(f"Fruit_{fi}", r, (bowl_x + dx, bowl_y + dy, sz + dz), mat, coll)

    # Suspended brass linear pendant mounted subtly high over North kitchen island.
    pend_z = 2.66
    make_cylinder(
        "Kitchen_Pendant_Bar",
        0.022,
        1.78,
        (cx, cy, pend_z),
        pal.brass,
        coll,
        rotation=(0.0, math.pi * 0.5, 0.0),
        vertices=20,
    )
    make_beveled_box(
        "Kitchen_Pendant_Diffuser",
        (1.66, 0.032, 0.014),
        (cx, cy, pend_z - 0.022),
        pal.lamp_glow,
        coll,
        bevel=0.004,
    )
    for dx in (-0.65, 0.65):
        make_cylinder(
            f"Kitchen_Pendant_Rod_{dx:+.2f}",
            0.005,
            3.2 - pend_z,
            (cx + dx, cy, (3.2 + pend_z) * 0.5),
            pal.bronze,
            coll,
            vertices=8,
        )

    # Shallow North wall cabinetry run behind kitchen island for architectural depth.
    cab_y = 7.66
    make_beveled_box(
        "Kitchen_Back_LowerCab",
        (3.4, 0.56, 0.88),
        (2.45, cab_y, 0.44),
        pal.walnut,
        coll,
        bevel=0.008,
        smooth=False,
    )
    make_beveled_box(
        "Kitchen_Back_Counter",
        (3.44, 0.60, 0.045),
        (2.45, cab_y, 0.9025),
        pal.marble,
        coll,
        bevel=0.006,
        smooth=False,
    )
    make_beveled_box(
        "Kitchen_Backsplash",
        (3.4, 0.028, 0.72),
        (2.45, 7.97, 1.28),
        pal.marble,
        coll,
        bevel=0.003,
        smooth=False,
    )
    make_beveled_box(
        "Kitchen_Back_Shelf",
        (3.0, 0.24, 0.038),
        (2.45, 7.84, 1.66),
        pal.oak_furn,
        coll,
        bevel=0.005,
    )
    for idx, (vx, r, h, mat) in enumerate(
        [
            (1.45, 0.06, 0.24, pal.ceramic_cream),
            (1.66, 0.075, 0.17, pal.ceramic_sage),
            (3.22, 0.065, 0.22, pal.ceramic_cream),
            (3.46, 0.055, 0.15, pal.pot),
        ]
    ):
        make_cylinder(
            f"Kitchen_Shelf_Vase_{idx}", r, h, (vx, 7.83, 1.68 + h * 0.5), mat, coll, bevel=0.008
        )


def _build_living_lounge(
    furniture: list[dict[str, Any]],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    (rug_x, rug_y, _), (rug_sx, rug_sy, _) = _lookup_furniture(
        furniture, "living_lounge", "rug", (2.4, 2.2, 0.01), (3.1, 2.4, 0.02)
    )
    make_beveled_box(
        "Lounge_Rug",
        (rug_sx, rug_sy, 0.020),
        (rug_x, rug_y, 0.010),
        pal.rug_boucle,
        coll,
        bevel=0.008,
        segments=2,
    )

    # Low-profile warm taupe linen sofa along West/South edge facing East/North toward coffee table.
    (sx_c, sy_c, _), (sofa_w, sofa_d, _) = _lookup_furniture(
        furniture, "living_lounge", "sofa", (1.28, 2.20, 0.42), (0.94, 2.25, 0.84)
    )
    orient_along_y = sofa_d >= sofa_w
    l_x, l_y = sofa_w, sofa_d
    sofa_grp = create_empty("Lounge_Sofa", coll, location=(sx_c, sy_c, 0.0))
    # Solid recessed plinth base.
    make_beveled_box(
        "Sofa_Plinth",
        (l_x - 0.06, l_y - 0.06, 0.14),
        (0.0, 0.0, 0.07),
        pal.walnut,
        coll,
        bevel=0.01,
        parent=sofa_grp,
    )
    # Seat platform + 3 plush cushions.
    make_beveled_box(
        "Sofa_Frame",
        (l_x, l_y, 0.22),
        (0.0, 0.0, 0.24),
        pal.sofa_linen,
        coll,
        bevel=0.04,
        segments=3,
        parent=sofa_grp,
    )
    if orient_along_y:
        for ci in range(3):
            cy = lerp(-l_y * 0.28, l_y * 0.28, ci / 2.0)
            make_beveled_box(
                f"Sofa_SeatCushion_{ci}",
                (l_x - 0.18, l_y * 0.29, 0.16),
                (0.07, cy, 0.39),
                pal.sofa_linen,
                coll,
                bevel=0.048,
                segments=3,
                parent=sofa_grp,
            )
            make_beveled_box(
                f"Sofa_BackCushion_{ci}",
                (0.18, l_y * 0.28, 0.36),
                (-l_x * 0.5 + 0.22, cy, 0.62),
                pal.sofa_linen,
                coll,
                bevel=0.052,
                segments=3,
                rotation=(0.0, -0.14, 0.0),
                parent=sofa_grp,
            )
        make_beveled_box(
            "Sofa_Backrest",
            (0.20, l_y, 0.56),
            (-l_x * 0.5 + 0.10, 0.0, 0.48),
            pal.sofa_linen,
            coll,
            bevel=0.045,
            segments=3,
            parent=sofa_grp,
        )
        for ay in (-l_y * 0.5 + 0.11, l_y * 0.5 - 0.11):
            make_beveled_box(
                f"Sofa_Arm_{ay:+.2f}",
                (l_x, 0.20, 0.42),
                (0.0, ay, 0.41),
                pal.sofa_linen,
                coll,
                bevel=0.045,
                segments=3,
                parent=sofa_grp,
            )
    else:
        for ci in range(3):
            cx = lerp(-l_x * 0.28, l_x * 0.28, ci / 2.0)
            make_beveled_box(
                f"Sofa_SeatCushion_{ci}",
                (l_x * 0.29, l_y - 0.18, 0.16),
                (cx, 0.07, 0.39),
                pal.sofa_linen,
                coll,
                bevel=0.048,
                segments=3,
                parent=sofa_grp,
            )
            make_beveled_box(
                f"Sofa_BackCushion_{ci}",
                (l_x * 0.28, 0.18, 0.36),
                (cx, -l_y * 0.5 + 0.22, 0.62),
                pal.sofa_linen,
                coll,
                bevel=0.052,
                segments=3,
                rotation=(0.14, 0.0, 0.0),
                parent=sofa_grp,
            )
        make_beveled_box(
            "Sofa_Backrest",
            (l_x, 0.20, 0.56),
            (0.0, -l_y * 0.5 + 0.10, 0.48),
            pal.sofa_linen,
            coll,
            bevel=0.045,
            segments=3,
            parent=sofa_grp,
        )
        for ax in (-l_x * 0.5 + 0.11, l_x * 0.5 - 0.11):
            make_beveled_box(
                f"Sofa_Arm_{ax:+.2f}",
                (0.20, l_y, 0.42),
                (ax, 0.0, 0.41),
                pal.sofa_linen,
                coll,
                bevel=0.045,
                segments=3,
                parent=sofa_grp,
            )

    # Travertine & walnut coffee table.
    (tx, ty, _), (tsx, tsy, tsz) = _lookup_furniture(
        furniture, "living_lounge", "coffee", (2.65, 2.20, 0.21), (0.85, 1.25, 0.42)
    )
    make_beveled_box(
        "Coffee_Table_Top",
        (tsx, tsy, 0.055),
        (tx, ty, tsz - 0.0275),
        pal.travertine,
        coll,
        bevel=0.016,
        segments=3,
    )
    make_beveled_box(
        "Coffee_Table_Base",
        (tsx * 0.62, tsy * 0.68, tsz - 0.055),
        (tx, ty, (tsz - 0.055) * 0.5),
        pal.walnut,
        coll,
        bevel=0.018,
        segments=2,
    )
    # Art books + ceramic accent vessel on coffee table (keeps opposite half clear for mug trials).
    make_beveled_box(
        "Coffee_Book_1",
        (0.24, 0.30, 0.032),
        (tx - 0.14, ty - 0.26, tsz + 0.016),
        pal.book_colors[1],
        coll,
        bevel=0.004,
        rotation=(0.0, 0.0, 0.12),
    )
    make_beveled_box(
        "Coffee_Book_2",
        (0.20, 0.25, 0.026),
        (tx - 0.14, ty - 0.25, tsz + 0.045),
        pal.book_colors[2],
        coll,
        bevel=0.004,
        rotation=(0.0, 0.0, -0.06),
    )
    make_cylinder(
        "Coffee_Candle",
        0.048,
        0.075,
        (tx + 0.12, ty + 0.26, tsz + 0.0375),
        pal.ceramic_cream,
        coll,
        bevel=0.008,
    )

    # Minimalist arc floor lamp tucked in SW corner (matching trajectory.json).
    (lamp_x, lamp_y, _), _ = _lookup_furniture(
        furniture, "living_lounge", "lamp", (0.85, 1.05, 0.85), (0.42, 0.42, 1.7)
    )
    make_cylinder(
        "FloorLamp_Base", 0.19, 0.04, (lamp_x, lamp_y, 0.02), pal.marble, coll, bevel=0.008
    )
    make_cylinder(
        "FloorLamp_Stem", 0.014, 1.82, (lamp_x, lamp_y, 0.92), pal.brass, coll, vertices=14
    )
    make_cylinder(
        "FloorLamp_Arm",
        0.011,
        0.78,
        (lamp_x + 0.36, lamp_y + 0.12, 1.82),
        pal.brass,
        coll,
        rotation=(0.0, math.pi * 0.5, 0.32),
        vertices=12,
    )
    make_cylinder(
        "FloorLamp_Shade",
        0.18,
        0.22,
        (lamp_x + 0.70, lamp_y + 0.24, 1.72),
        pal.lamp_shade,
        coll,
        radius_top=0.12,
        bevel=0.01,
    )
    make_uv_sphere(
        "FloorLamp_Bulb", 0.048, (lamp_x + 0.70, lamp_y + 0.24, 1.66), pal.lamp_glow, coll
    )

    # Sculptural olive tree planter in NW lounge flank (matching trajectory.json).
    (pl_x, pl_y, _), _ = _lookup_furniture(
        furniture, "living_lounge", "planter", (0.75, 2.75, 0.6), (0.52, 0.52, 1.2)
    )
    _build_planter("Lounge_Planter", (pl_x, pl_y), pal, coll, scale=1.08)


def _build_home_office(
    furniture: list[dict[str, Any]],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    (dx, dy, _), (dsx, dsy, dsz) = _lookup_furniture(
        furniture, "home_office", "desk", (7.6, 5.7, 0.38), (1.8, 0.8, 0.76)
    )
    top_t = 0.046
    # American walnut desk slab.
    make_beveled_box(
        "Office_Desk_Top",
        (dsx, dsy, top_t),
        (dx, dy, dsz - top_t * 0.5),
        pal.walnut,
        coll,
        bevel=0.010,
        segments=2,
    )
    # Sleek tapered bronze-charcoal desk legs + right-side drawer pedestal.
    leg_h = dsz - top_t
    make_beveled_box(
        "Office_Desk_Pedestal",
        (0.42, dsy - 0.14, leg_h - 0.06),
        (dx + dsx * 0.5 - 0.27, dy, (leg_h - 0.06) * 0.5 + 0.06),
        pal.charcoal,
        coll,
        bevel=0.008,
        smooth=False,
    )
    for lx_off, ly_off in [
        (-dsx * 0.5 + 0.12, -dsy * 0.5 + 0.10),
        (-dsx * 0.5 + 0.12, dsy * 0.5 - 0.10),
        (dsx * 0.5 - 0.27, 0.0),
    ]:
        if lx_off > 0.0:
            continue
        make_cylinder(
            f"Office_Desk_Leg_{ly_off:+.2f}",
            0.022,
            leg_h,
            (dx + lx_off, dy + ly_off, leg_h * 0.5),
            pal.bronze,
            coll,
            radius_top=0.028,
            vertices=16,
        )

    # Curved ultrawide monitor facing South (matching trajectory.json).
    (mon_x, mon_y, _), _ = _lookup_furniture(
        furniture, "home_office", "monitor", (dx + 0.35, dy + 0.18, 0.98), (0.68, 0.18, 0.42)
    )
    make_beveled_box(
        "Monitor_Base",
        (0.24, 0.18, 0.016),
        (mon_x, mon_y + 0.04, dsz + 0.008),
        pal.titanium,
        coll,
        bevel=0.004,
    )
    make_cylinder(
        "Monitor_Stand",
        0.018,
        0.24,
        (mon_x, mon_y + 0.06, dsz + 0.12),
        pal.titanium,
        coll,
        vertices=14,
    )
    # Curved monitor body built from 7 smooth segments.
    mon_grp = create_empty("Office_Monitor", coll, location=(mon_x, mon_y, dsz + 0.34))
    bm = bmesh.new()
    segs = 14
    width = 0.84
    height = 0.34
    thick = 0.020
    arc_depth = 0.085
    front_b: list[bmesh.types.BMVert] = []
    front_t: list[bmesh.types.BMVert] = []
    back_b: list[bmesh.types.BMVert] = []
    back_t: list[bmesh.types.BMVert] = []
    for i in range(segs + 1):
        u = i / segs * 2.0 - 1.0
        px = u * width * 0.5
        py = -arc_depth * (u * u)
        front_b.append(bm.verts.new((px, py - thick * 0.5, -height * 0.5)))
        front_t.append(bm.verts.new((px, py - thick * 0.5, height * 0.5)))
        back_b.append(bm.verts.new((px, py + thick * 0.5, -height * 0.5)))
        back_t.append(bm.verts.new((px, py + thick * 0.5, height * 0.5)))
    for i in range(segs):
        bm.faces.new((front_b[i], front_b[i + 1], front_t[i + 1], front_t[i]))
        bm.faces.new((back_b[i + 1], back_b[i], back_t[i], back_t[i + 1]))
        bm.faces.new((front_t[i], front_t[i + 1], back_t[i + 1], back_t[i]))
        bm.faces.new((back_b[i], back_b[i + 1], front_b[i + 1], front_b[i]))
    bm.faces.new((back_b[0], front_b[0], front_t[0], back_t[0]))
    bm.faces.new((front_b[-1], back_b[-1], back_t[-1], front_t[-1]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    body_mesh = bpy.data.meshes.new("Monitor_Body_Mesh")
    bm.to_mesh(body_mesh)
    bm.free()
    set_smooth_shading(body_mesh, True)
    mon_body = bpy.data.objects.new("Monitor_Body", body_mesh)
    mon_body.data.materials.append(pal.charcoal)
    mon_body.parent = mon_grp
    link_object(mon_body, coll)

    # Glowing display plane tucked cleanly on the South face.
    bm_s = bmesh.new()
    s_b: list[bmesh.types.BMVert] = []
    s_t: list[bmesh.types.BMVert] = []
    for i in range(segs + 1):
        u = i / segs * 2.0 - 1.0
        px = u * (width - 0.024) * 0.5
        py = -arc_depth * (u * u) - thick * 0.5 - 0.0025
        s_b.append(bm_s.verts.new((px, py, -(height - 0.026) * 0.5)))
        s_t.append(bm_s.verts.new((px, py, (height - 0.026) * 0.5)))
    for i in range(segs):
        bm_s.faces.new((s_b[i], s_b[i + 1], s_t[i + 1], s_t[i]))
    bmesh.ops.recalc_face_normals(bm_s, faces=bm_s.faces)
    scr_mesh = bpy.data.meshes.new("Monitor_Screen_Mesh")
    bm_s.to_mesh(scr_mesh)
    bm_s.free()
    set_smooth_shading(scr_mesh, True)
    mon_scr = bpy.data.objects.new("Monitor_Screen", scr_mesh)
    mon_scr.data.materials.append(pal.monitor)
    mon_scr.parent = mon_grp
    link_object(mon_scr, coll)

    # Sleek keyboard & desk mat (leaves (7.45, 5.55) perch completely clean & unobstructed!).
    make_beveled_box(
        "Office_Keyboard",
        (0.36, 0.13, 0.014),
        (dx + 0.25, dy - 0.12, dsz + 0.007),
        pal.titanium,
        coll,
        bevel=0.004,
    )

    # Articulated brass/charcoal task lamp (exact connected segments from trajectory.json).
    (tl_x, tl_y, _), _ = _lookup_furniture(
        furniture, "home_office", "task_lamp", (dx - 0.68, dy + 0.16, 0.96), (0.2, 0.24, 0.4)
    )
    make_cylinder(
        "TaskLamp_Base", 0.08, 0.022, (tl_x, tl_y, dsz + 0.011), pal.charcoal, coll, bevel=0.004
    )
    tl_p0 = Vector((tl_x, tl_y, dsz + 0.022))
    tl_p1 = Vector((tl_x - 0.09, tl_y - 0.02, dsz + 0.30))
    tl_p2 = Vector((tl_x + 0.11, tl_y - 0.07, dsz + 0.47))
    for seg_name, a, b, rad in (
        ("TaskLamp_Arm1", tl_p0, tl_p1, 0.0085),
        ("TaskLamp_Arm2", tl_p1, tl_p2, 0.0075),
    ):
        d_vec = b - a
        arm_obj = make_cylinder(
            seg_name, rad, d_vec.length, tuple((a + b) * 0.5), pal.brass, coll, vertices=12
        )
        arm_obj.rotation_mode = "QUATERNION"
        arm_obj.rotation_quaternion = Vector((0.0, 0.0, 1.0)).rotation_difference(
            d_vec.normalized()
        )
    make_uv_sphere("TaskLamp_Elbow", 0.015, tuple(tl_p1), pal.brass, coll, segments=12, rings=8)
    make_cylinder(
        "TaskLamp_Head",
        0.068,
        0.095,
        (tl_p2.x + 0.03, tl_p2.y - 0.01, tl_p2.z - 0.025),
        pal.charcoal,
        coll,
        radius_top=0.032,
        rotation=(0.0, -0.52, 0.0),
    )
    make_uv_sphere(
        "TaskLamp_Bulb",
        0.028,
        (tl_p2.x + 0.045, tl_p2.y - 0.01, tl_p2.z - 0.055),
        pal.lamp_glow,
        coll,
    )

    # Ergonomic matte-charcoal office chair tucked North so robot sightline stays wide open.
    (ch_x, ch_y, _), _ = _lookup_furniture(
        furniture, "home_office", "chair", (dx, dy + 0.62, 0.48), (0.54, 0.54, 0.96)
    )
    chair = create_empty("Office_Chair", coll, location=(ch_x, ch_y, 0.0))
    chair.rotation_euler = Euler((0.0, 0.0, math.radians(-18.0)), "XYZ")
    make_cylinder(
        "Chair_Hub", 0.042, 0.42, (0.0, 0.0, 0.24), pal.bronze, coll, parent=chair, vertices=14
    )
    for k in range(5):
        ang = k / 5.0 * math.tau
        make_beveled_box(
            f"Chair_Leg_{k}",
            (0.28, 0.028, 0.026),
            (math.cos(ang) * 0.14, math.sin(ang) * 0.14, 0.055),
            pal.bronze,
            coll,
            bevel=0.005,
            rotation=(0.0, 0.0, ang),
            parent=chair,
        )
        make_cylinder(
            f"Chair_Caster_{k}",
            0.024,
            0.024,
            (math.cos(ang) * 0.26, math.sin(ang) * 0.26, 0.024),
            pal.charcoal,
            coll,
            rotation=(math.pi * 0.5, 0.0, ang),
            parent=chair,
            vertices=12,
        )
    make_beveled_box(
        "Chair_Seat",
        (0.46, 0.44, 0.068),
        (0.0, 0.0, 0.47),
        pal.charcoal,
        coll,
        bevel=0.025,
        segments=3,
        parent=chair,
    )
    make_beveled_box(
        "Chair_Back",
        (0.42, 0.055, 0.52),
        (0.0, 0.21, 0.78),
        pal.charcoal,
        coll,
        bevel=0.022,
        segments=3,
        rotation=(-0.10, 0.0, 0.0),
        parent=chair,
    )

    # Architectural bookshelf along North wall behind Home Office (matching trajectory.json).
    (bs_x, bs_y, _), (bs_w, bs_d, bs_h) = _lookup_furniture(
        furniture, "home_office", "bookshelf", (7.6, 7.78, 1.05), (1.8, 0.28, 2.1)
    )
    make_beveled_box(
        "Office_Shelf_Back",
        (bs_w, 0.03, bs_h),
        (bs_x, 7.96, bs_h * 0.5),
        pal.walnut,
        coll,
        bevel=0.004,
    )
    for sx_off in (-bs_w * 0.49, 0.0, bs_w * 0.49):
        make_beveled_box(
            f"Office_Shelf_Upright_{sx_off:+.2f}",
            (0.038, bs_d, bs_h),
            (bs_x + sx_off, bs_y, bs_h * 0.5),
            pal.bronze,
            coll,
            bevel=0.004,
        )
    for si, sz_p in enumerate([0.46, 0.88, 1.30, 1.72, bs_h - 0.02]):
        make_beveled_box(
            f"Office_Shelf_Board_{si}",
            (bs_w, bs_d, 0.036),
            (bs_x, bs_y, sz_p),
            pal.walnut,
            coll,
            bevel=0.004,
        )
        if si < 3:
            # Rows of muted hardcover books with subtle height variation.
            for bi in range(6):
                bx = bs_x - 0.72 + bi * 0.068 + (0.0 if si % 2 == 0 else 0.90)
                bh = 0.20 + ((bi * 7 + si * 3) % 5) * 0.018
                make_beveled_box(
                    f"Shelf_Book_{si}_{bi}",
                    (0.044, 0.19, bh),
                    (bx, bs_y, sz_p + 0.018 + bh * 0.5),
                    pal.book_colors[(bi + si) % len(pal.book_colors)],
                    coll,
                    bevel=0.004,
                    segments=1,
                )
            # Decorative ceramic piece on the opposite bay.
            vx = bs_x + (0.45 if si % 2 == 0 else -0.45)
            make_cylinder(
                f"Shelf_Sculpt_{si}",
                0.060,
                0.19,
                (vx, bs_y, sz_p + 0.113),
                pal.ceramic_cream if si != 1 else pal.ceramic_sage,
                coll,
                bevel=0.01,
            )

    # Framed minimalist gallery artwork between Kitchen and Home Office on North wall.
    art_mat = make_art_canvas_material("Mat_Gallery_Art", "#2F4154", "#C46E4E", "#D6C5AF")
    make_beveled_box(
        "Gallery_Art_Frame",
        (1.12, 0.045, 1.38),
        (5.15, 7.95, 1.72),
        pal.oak_furn,
        coll,
        bevel=0.006,
        smooth=False,
    )
    make_beveled_box(
        "Gallery_Art_Canvas",
        (1.02, 0.018, 1.28),
        (5.15, 7.93, 1.72),
        art_mat,
        coll,
        bevel=0.002,
        smooth=False,
    )


def _build_dining_nook(
    furniture: list[dict[str, Any]],
    pal: MaterialPalette,
    coll: bpy.types.Collection,
) -> None:
    (cx, cy, _), (tsx, tsy, tsz) = _lookup_furniture(
        furniture, "dining_nook", "table", (7.5, 2.3, 0.38), (1.8, 1.0, 0.76)
    )
    top_t = 0.048
    make_beveled_box(
        "Dining_Table_Top",
        (tsx, tsy, top_t),
        (cx, cy, tsz - top_t * 0.5),
        pal.oak_furn,
        coll,
        bevel=0.016,
        segments=3,
    )
    for lx_off, ly_off in [
        (-tsx * 0.40, -tsy * 0.36),
        (tsx * 0.40, -tsy * 0.36),
        (-tsx * 0.40, tsy * 0.36),
        (tsx * 0.40, tsy * 0.36),
    ]:
        make_cylinder(
            f"Dining_Leg_{lx_off:+.2f}_{ly_off:+.2f}",
            0.026,
            tsz - top_t,
            (cx + lx_off, cy + ly_off, (tsz - top_t) * 0.5),
            pal.oak_furn,
            coll,
            radius_top=0.040,
            vertices=16,
        )

    # 4 minimalist curved-back oak chairs.
    chair_specs = [
        (cx - 0.50, cy - tsy * 0.5 - 0.24, 0.0),
        (cx + 0.50, cy - tsy * 0.5 - 0.24, 0.0),
        (cx - 0.50, cy + tsy * 0.5 + 0.24, math.pi),
        (cx + 0.50, cy + tsy * 0.5 + 0.24, math.pi),
    ]
    for ci, (ch_x, ch_y, rot_z) in enumerate(chair_specs):
        cg = create_empty(f"Dining_Chair_{ci}", coll, location=(ch_x, ch_y, 0.0))
        cg.rotation_euler = Euler((0.0, 0.0, rot_z), "XYZ")
        make_beveled_box(
            f"DChair_{ci}_Seat",
            (0.44, 0.42, 0.045),
            (0.0, 0.0, 0.45),
            pal.sofa_linen,
            coll,
            bevel=0.018,
            parent=cg,
        )
        make_beveled_box(
            f"DChair_{ci}_Back",
            (0.44, 0.048, 0.22),
            (0.0, -0.19, 0.72),
            pal.oak_furn,
            coll,
            bevel=0.014,
            parent=cg,
        )
        for lx, ly, lh in [
            (-0.18, -0.17, 0.72),
            (0.18, -0.17, 0.72),
            (-0.18, 0.17, 0.44),
            (0.18, 0.17, 0.44),
        ]:
            make_cylinder(
                f"DChair_{ci}_Leg_{lx:+.2f}_{ly:+.2f}",
                0.016,
                lh,
                (lx, ly, lh * 0.5),
                pal.oak_furn,
                coll,
                radius_top=0.020,
                parent=cg,
                vertices=10,
            )

    # Centerpiece ceramic vase with delicate botanical stems (offset slightly from center).
    vx, vy = cx + 0.42, cy + 0.08
    make_cylinder(
        "Dining_Vase",
        0.072,
        0.24,
        (vx, vy, tsz + 0.12),
        pal.ceramic_cream,
        coll,
        radius_top=0.046,
        bevel=0.012,
    )
    for si, (rx, ry, h) in enumerate(
        [(0.18, -0.12, 0.34), (-0.15, 0.18, 0.38), (0.06, 0.20, 0.30)]
    ):
        make_cylinder(
            f"Dining_Stem_{si}",
            0.005,
            h,
            (vx + math.sin(ry) * 0.05, vy + math.sin(rx) * 0.05, tsz + 0.24 + h * 0.35),
            pal.foliage,
            coll,
            rotation=(rx, ry, 0.0),
            vertices=6,
        )

    # Sculptural cordless warm table accent lamp on dining table (keeps cutaway sightlines clear).
    dl_x, dl_y = cx - 0.36, cy - 0.12
    make_cylinder(
        "Dining_TableLamp_Base",
        0.058,
        0.16,
        (dl_x, dl_y, tsz + 0.08),
        pal.brass,
        coll,
        radius_top=0.036,
        bevel=0.008,
        vertices=24,
    )
    make_cylinder(
        "Dining_TableLamp_Dome",
        0.125,
        0.082,
        (dl_x, dl_y, tsz + 0.19),
        pal.brass,
        coll,
        radius_top=0.072,
        bevel=0.014,
        vertices=28,
    )
    make_uv_sphere("Dining_TableLamp_Glow", 0.042, (dl_x, dl_y, tsz + 0.16), pal.lamp_glow, coll)
    # Sculptural planter in NE/SE dining flank.
    _build_planter("Dining_Planter", (9.22, 1.05), pal, coll, scale=0.92)


def build_loft(trajectory: dict[str, Any], pal: MaterialPalette) -> bpy.types.Collection:
    coll = get_or_create_collection("Loft")
    raw_size = trajectory.get("loft_size_m", [10.0, 8.0, 3.2])
    loft_size = (float(raw_size[0]), float(raw_size[1]), float(raw_size[2]))
    furniture = list(trajectory.get("furniture", []))

    _build_loft_shell(loft_size, pal, coll)
    _build_kitchen_island(furniture, pal, coll)
    _build_living_lounge(furniture, pal, coll)
    _build_home_office(furniture, pal, coll)
    _build_dining_nook(furniture, pal, coll)
    return coll


# ---------------------------------------------------------------------------
# Articulated Unitree G1-style PBR Humanoid (~1.32 m tall)
# ---------------------------------------------------------------------------


@dataclass
class HumanoidRig:
    root: bpy.types.Object
    pelvis: bpy.types.Object
    torso: bpy.types.Object
    neck: bpy.types.Object
    thigh_l: bpy.types.Object
    shin_l: bpy.types.Object
    foot_l: bpy.types.Object
    thigh_r: bpy.types.Object
    shin_r: bpy.types.Object
    foot_r: bpy.types.Object
    shoulder_l: bpy.types.Object
    elbow_l: bpy.types.Object
    shoulder_r: bpy.types.Object
    elbow_r: bpy.types.Object


def build_humanoid(pal: MaterialPalette) -> HumanoidRig:
    coll = get_or_create_collection("Humanoid")
    root = create_empty("G1_Root", coll)
    pelvis = create_empty("G1_Pelvis", coll, parent=root, location=(0.0, 0.0, HIP_REST_Z))

    # Pelvis housing (sleek titanium waist fairing + charcoal mechanical core).
    make_beveled_box(
        "G1_Pelvis_Core",
        (0.155, 0.215, 0.115),
        (0.0, 0.0, 0.0),
        pal.carbon,
        coll,
        bevel=0.025,
        segments=2,
        parent=pelvis,
    )
    make_beveled_box(
        "G1_Pelvis_FrontPlate",
        (0.055, 0.185, 0.095),
        (0.068, 0.0, 0.005),
        pal.titanium,
        coll,
        bevel=0.018,
        segments=2,
        parent=pelvis,
    )
    # Waist rotary actuator drum.
    make_cylinder(
        "G1_Waist_Actuator",
        0.072,
        0.062,
        (0.0, 0.0, 0.072),
        pal.carbon,
        coll,
        bevel=0.008,
        parent=pelvis,
        vertices=24,
    )

    # Torso pivot.
    torso = create_empty("G1_Torso", coll, parent=pelvis, location=(0.0, 0.0, TORSO_Z_REL))
    # Dark inner chassis spine.
    make_beveled_box(
        "G1_Torso_Core",
        (0.165, 0.245, 0.300),
        (0.0, 0.0, 0.165),
        pal.carbon,
        coll,
        bevel=0.032,
        segments=3,
        parent=torso,
    )
    # Sculpted titanium-silver chest carapace & back pack.
    make_beveled_box(
        "G1_Chest_Armor",
        (0.140, 0.268, 0.215),
        (0.048, 0.0, 0.205),
        pal.titanium,
        coll,
        bevel=0.036,
        segments=3,
        rotation=(0.0, 0.08, 0.0),
        parent=torso,
    )
    make_beveled_box(
        "G1_Back_Pack",
        (0.090, 0.205, 0.220),
        (-0.085, 0.0, 0.195),
        pal.titanium,
        coll,
        bevel=0.028,
        segments=2,
        parent=torso,
    )
    # Glowing chest core status ring (matches visor color: amber left / cyan right).
    make_torus_object(
        "G1_Chest_LED_Ring",
        0.030,
        0.0055,
        (0.120, 0.0, 0.220),
        pal.accent_led,
        coll,
        rotation=(0.0, math.pi * 0.5, 0.0),
        parent=torso,
        major_seg=28,
        minor_seg=8,
    )
    make_cylinder(
        "G1_Chest_Sensor",
        0.022,
        0.016,
        (0.118, 0.0, 0.220),
        pal.smoked_glass,
        coll,
        rotation=(0.0, math.pi * 0.5, 0.0),
        parent=torso,
        vertices=20,
    )

    # Neck & iconic Unitree G1 helmet head.
    neck = create_empty("G1_Neck", coll, parent=torso, location=(NECK_X, 0.0, NECK_Z_REL))
    make_cylinder(
        "G1_Neck_Post",
        0.036,
        0.072,
        (0.0, 0.0, 0.025),
        pal.carbon,
        coll,
        parent=neck,
        vertices=18,
    )
    # Helmet titanium cranium shell.
    make_uv_sphere(
        "G1_Head_Shell",
        0.095,
        (0.008, 0.0, 0.112),
        pal.titanium,
        coll,
        scale=(1.12, 0.94, 1.05),
        segments=28,
        rings=18,
        parent=neck,
    )
    # Smoked glossy glass faceplate wrap across +X front.
    make_uv_sphere(
        "G1_Head_Faceplate",
        0.086,
        (0.034, 0.0, 0.108),
        pal.smoked_glass,
        coll,
        scale=(1.02, 0.90, 0.92),
        segments=24,
        rings=16,
        parent=neck,
    )
    # Side ear actuator caps.
    for side, sy in (("L", 0.090), ("R", -0.090)):
        make_cylinder(
            f"G1_Head_Ear_{side}",
            0.030,
            0.022,
            (0.004, sy, 0.110),
            pal.carbon,
            coll,
            rotation=(math.pi * 0.5, 0.0, 0.0),
            parent=neck,
            vertices=18,
        )
    # Recessed glowing curved LED visor strip spanning front of faceplate.
    bm_v = bmesh.new()
    v_segs = 18
    v_h = 0.017
    v_thick = 0.008
    vr_x, vr_y = 0.118, 0.079
    vb_o, vt_o = [], []
    for i in range(v_segs + 1):
        ang = lerp(-0.98, 0.98, i / v_segs)
        px = 0.010 + math.cos(ang) * vr_x
        py = math.sin(ang) * vr_y
        vb_o.append(bm_v.verts.new((px, py, 0.116 - v_h * 0.5)))
        vt_o.append(bm_v.verts.new((px, py, 0.116 + v_h * 0.5)))
    v_front_faces = [
        bm_v.faces.new((vb_o[i], vb_o[i + 1], vt_o[i + 1], vt_o[i])) for i in range(v_segs)
    ]
    bmesh.ops.solidify(bm_v, geom=v_front_faces, thickness=v_thick)
    bmesh.ops.recalc_face_normals(bm_v, faces=bm_v.faces)
    v_mesh = bpy.data.meshes.new("G1_Visor_Mesh")
    bm_v.to_mesh(v_mesh)
    bm_v.free()
    set_smooth_shading(v_mesh, True)
    visor_obj = bpy.data.objects.new("G1_Visor_LED", v_mesh)
    visor_obj.data.materials.append(pal.visor)
    visor_obj.parent = neck
    link_object(visor_obj, coll)

    # Legs (hip -> thigh -> knee/shin -> ankle/foot).
    def _build_leg(
        side: str, y_off: float
    ) -> tuple[bpy.types.Object, bpy.types.Object, bpy.types.Object]:
        thigh = create_empty(f"G1_Thigh_{side}", coll, parent=pelvis, location=(0.0, y_off, 0.0))
        # Hip rotary drum.
        make_cylinder(
            f"G1_HipJoint_{side}",
            0.048,
            0.068,
            (0.0, 0.0, 0.0),
            pal.carbon,
            coll,
            rotation=(math.pi * 0.5, 0.0, 0.0),
            parent=thigh,
            vertices=20,
        )
        # Sculpted thigh fairing.
        make_beveled_box(
            f"G1_Thigh_Core_{side}",
            (0.095, 0.088, THIGH_LEN - 0.025),
            (0.0, 0.0, -THIGH_LEN * 0.5),
            pal.carbon,
            coll,
            bevel=0.022,
            segments=2,
            parent=thigh,
        )
        make_beveled_box(
            f"G1_Thigh_Plate_{side}",
            (0.105, 0.098, THIGH_LEN * 0.66),
            (0.012, 0.0, -THIGH_LEN * 0.48),
            pal.titanium,
            coll,
            bevel=0.024,
            segments=2,
            parent=thigh,
        )

        shin = create_empty(f"G1_Shin_{side}", coll, parent=thigh, location=(0.0, 0.0, -THIGH_LEN))
        make_cylinder(
            f"G1_KneeJoint_{side}",
            0.041,
            0.072,
            (0.0, 0.0, 0.0),
            pal.carbon,
            coll,
            rotation=(math.pi * 0.5, 0.0, 0.0),
            parent=shin,
            vertices=20,
        )
        make_beveled_box(
            f"G1_Shin_Core_{side}",
            (0.078, 0.074, SHIN_LEN - 0.02),
            (-0.004, 0.0, -SHIN_LEN * 0.5),
            pal.carbon,
            coll,
            bevel=0.018,
            segments=2,
            parent=shin,
        )
        make_beveled_box(
            f"G1_Shin_Plate_{side}",
            (0.082, 0.080, SHIN_LEN * 0.68),
            (0.014, 0.0, -SHIN_LEN * 0.46),
            pal.titanium,
            coll,
            bevel=0.018,
            segments=2,
            parent=shin,
        )

        foot = create_empty(f"G1_Foot_{side}", coll, parent=shin, location=(0.0, 0.0, -SHIN_LEN))
        make_cylinder(
            f"G1_AnkleJoint_{side}",
            0.030,
            0.062,
            (0.0, 0.0, 0.0),
            pal.carbon,
            coll,
            rotation=(math.pi * 0.5, 0.0, 0.0),
            parent=foot,
            vertices=16,
        )
        make_beveled_box(
            f"G1_Foot_Sole_{side}",
            (0.205, 0.088, 0.030),
            (0.046, 0.0, -FOOT_SOLE_H + 0.015),
            pal.charcoal,
            coll,
            bevel=0.008,
            segments=2,
            parent=foot,
        )
        make_beveled_box(
            f"G1_Foot_Shell_{side}",
            (0.165, 0.076, 0.036),
            (0.038, 0.0, -FOOT_SOLE_H + 0.044),
            pal.titanium,
            coll,
            bevel=0.012,
            segments=2,
            parent=foot,
        )
        return thigh, shin, foot

    thigh_l, shin_l, foot_l = _build_leg("L", HIP_HALF_W)
    thigh_r, shin_r, foot_r = _build_leg("R", -HIP_HALF_W)

    # Arms (shoulder -> upper arm -> elbow -> forearm/hand).
    def _build_arm(side: str, y_off: float) -> tuple[bpy.types.Object, bpy.types.Object]:
        shoulder = create_empty(
            f"G1_Shoulder_{side}",
            coll,
            parent=torso,
            location=(SHOULDER_X, y_off, SHOULDER_Z_REL),
        )
        make_uv_sphere(
            f"G1_Shoulder_Joint_{side}", 0.046, (0.0, 0.0, 0.0), pal.carbon, coll, parent=shoulder
        )
        make_beveled_box(
            f"G1_Pauldron_{side}",
            (0.095, 0.078, 0.088),
            (0.0, math.copysign(0.022, y_off), 0.012),
            pal.titanium,
            coll,
            bevel=0.022,
            segments=2,
            parent=shoulder,
        )
        make_cylinder(
            f"G1_UpperArm_{side}",
            0.034,
            UPPER_ARM_LEN - 0.02,
            (0.0, math.copysign(0.012, y_off), -UPPER_ARM_LEN * 0.5),
            pal.carbon,
            coll,
            radius_top=0.040,
            parent=shoulder,
            vertices=18,
        )
        make_beveled_box(
            f"G1_UpperArm_Plate_{side}",
            (0.068, 0.062, UPPER_ARM_LEN * 0.58),
            (0.008, math.copysign(0.018, y_off), -UPPER_ARM_LEN * 0.50),
            pal.titanium,
            coll,
            bevel=0.014,
            segments=2,
            parent=shoulder,
        )

        elbow = create_empty(
            f"G1_Elbow_{side}",
            coll,
            parent=shoulder,
            location=(0.0, math.copysign(0.012, y_off), -UPPER_ARM_LEN),
        )
        make_cylinder(
            f"G1_ElbowJoint_{side}",
            0.030,
            0.056,
            (0.0, 0.0, 0.0),
            pal.carbon,
            coll,
            rotation=(math.pi * 0.5, 0.0, 0.0),
            parent=elbow,
            vertices=16,
        )
        make_cylinder(
            f"G1_Forearm_{side}",
            0.026,
            FOREARM_LEN - 0.045,
            (0.0, 0.0, -FOREARM_LEN * 0.42),
            pal.titanium,
            coll,
            radius_top=0.035,
            parent=elbow,
            vertices=16,
        )
        make_torus_object(
            f"G1_Wrist_LED_{side}",
            0.028,
            0.004,
            (0.0, 0.0, -FOREARM_LEN * 0.78),
            pal.accent_led,
            coll,
            parent=elbow,
            major_seg=20,
            minor_seg=6,
        )
        make_beveled_box(
            f"G1_Hand_{side}",
            (0.052, 0.034, 0.068),
            (0.006, 0.0, -FOREARM_LEN * 0.90),
            pal.carbon,
            coll,
            bevel=0.010,
            segments=2,
            parent=elbow,
        )
        return shoulder, elbow

    shoulder_l, elbow_l = _build_arm("L", SHOULDER_Y)
    shoulder_r, elbow_r = _build_arm("R", -SHOULDER_Y)

    return HumanoidRig(
        root=root,
        pelvis=pelvis,
        torso=torso,
        neck=neck,
        thigh_l=thigh_l,
        shin_l=shin_l,
        foot_l=foot_l,
        thigh_r=thigh_r,
        shin_r=shin_r,
        foot_r=foot_r,
        shoulder_l=shoulder_l,
        elbow_l=elbow_l,
        shoulder_r=shoulder_r,
        elbow_r=elbow_r,
    )


def pose_humanoid(rig: HumanoidRig, state: dict[str, Any], *, t_s: float) -> None:
    """Apply smooth arc-length-driven bipedal gait and head scan pose."""
    x = float(state.get("x", 0.0))
    y = float(state.get("y", 0.0))
    yaw = float(state.get("yaw", 0.0))
    head_pan = float(state.get("head_pan", 0.0))
    speed = float(state.get("speed", 0.0))
    arc_len = float(state.get("arc_len", 0.0))
    mug_found = bool(state.get("mug_found", False))

    rig.root.location = (x, y, 0.0)
    rig.root.rotation_euler = Euler((0.0, 0.0, yaw), "XYZ")

    walk_w = smoothstep(speed / 0.35)
    phase = (arc_len / STRIDE_LEN) * math.tau
    s = math.sin(phase)
    c = math.cos(phase)

    # Idle subtle breathing when stationary.
    breath = math.sin(t_s * 2.1) * 0.005 * (1.0 - walk_w)

    # Positive Y rotation swings hanging (-Z) limb BACK (-X); negative Y swings FORWARD (+X).
    hip_amp = 0.44 * walk_w
    thigh_l_pitch = -hip_amp * s
    thigh_r_pitch = hip_amp * s

    # Swing knee flexion lifts foot cleanly off the oak floor; stance knee stays slightly bent.
    knee_l = (0.06 + 0.56 * max(0.0, c) + 0.09 * max(0.0, -s)) * walk_w + 0.04 * (1.0 - walk_w)
    knee_r = (0.06 + 0.56 * max(0.0, -c) + 0.09 * max(0.0, s)) * walk_w + 0.04 * (1.0 - walk_w)

    # Level ankles to stay grounded.
    foot_l_pitch = -(thigh_l_pitch + knee_l) * 0.85
    foot_r_pitch = -(thigh_r_pitch + knee_r) * 0.85

    bob = -0.022 * abs(c) * walk_w + breath
    hip_roll = 0.032 * s * walk_w
    rig.pelvis.location = (0.0, 0.0, HIP_REST_Z + bob)
    rig.pelvis.rotation_euler = Euler((hip_roll, 0.0, 0.0), "XYZ")

    rig.thigh_l.rotation_euler = Euler((0.0, thigh_l_pitch, 0.0), "XYZ")
    rig.shin_l.rotation_euler = Euler((0.0, knee_l, 0.0), "XYZ")
    rig.foot_l.rotation_euler = Euler((0.0, foot_l_pitch, 0.0), "XYZ")

    rig.thigh_r.rotation_euler = Euler((0.0, thigh_r_pitch, 0.0), "XYZ")
    rig.shin_r.rotation_euler = Euler((0.0, knee_r, 0.0), "XYZ")
    rig.foot_r.rotation_euler = Euler((0.0, foot_r_pitch, 0.0), "XYZ")

    # Athletic forward lean + counter-rotating torso yaw.
    torso_pitch = 0.075 * walk_w + (0.045 if mug_found else 0.0)
    torso_yaw = -0.095 * s * walk_w
    rig.torso.rotation_euler = Euler((-hip_roll * 0.55, torso_pitch, torso_yaw), "XYZ")

    # Counter-swinging arms with subtle natural splay and elbow bend.
    arm_amp = 0.36 * walk_w
    arm_l_pitch = arm_amp * s - 0.05 * (1.0 - walk_w)
    arm_r_pitch = -arm_amp * s - 0.05 * (1.0 - walk_w)
    elbow_l_bend = -(0.28 + 0.24 * max(0.0, -s)) * walk_w - 0.22 * (1.0 - walk_w)
    elbow_r_bend = -(0.28 + 0.24 * max(0.0, s)) * walk_w - 0.22 * (1.0 - walk_w)
    rig.shoulder_l.rotation_euler = Euler((0.07, arm_l_pitch, 0.0), "XYZ")
    rig.elbow_l.rotation_euler = Euler((0.0, elbow_l_bend, 0.0), "XYZ")
    rig.shoulder_r.rotation_euler = Euler((-0.07, arm_r_pitch, 0.0), "XYZ")
    rig.elbow_r.rotation_euler = Euler((0.0, elbow_r_bend, 0.0), "XYZ")

    # Head scanning pan + subtle attentive downward gaze toward mug when found.
    head_pitch = 0.08 * walk_w
    if mug_found:
        head_pitch = 0.20 + 0.06 * math.sin(t_s * 5.2)
    rig.neck.rotation_euler = Euler((0.0, head_pitch, clamp(head_pan, -0.75, 0.75)), "XYZ")


# ---------------------------------------------------------------------------
# 3D Storytelling Overlays (LOCI Memory Nodes, Spatial Trail, Novelty & VLM Rings)
# ---------------------------------------------------------------------------


@dataclass
class PulseRing:
    obj: bpy.types.Object
    mat: bpy.types.Material
    bsdf: bpy.types.Node
    base_strength: float


@dataclass
class OverlaySystem:
    coll_right: bpy.types.Collection
    coll_left: bpy.types.Collection
    coll_arc: bpy.types.Collection
    memory_nodes: list[tuple[dict[str, Any], bpy.types.Object]] = field(default_factory=list)
    trail_segments: list[tuple[int, bpy.types.Object]] = field(default_factory=list)
    right_spike_outer: list[PulseRing] = field(default_factory=list)
    right_spike_inner: list[PulseRing] = field(default_factory=list)
    right_match_rings: list[PulseRing] = field(default_factory=list)
    left_vlm_rings: list[PulseRing] = field(default_factory=list)
    left_visor_rings: list[PulseRing] = field(default_factory=list)
    arc_beads: list[bpy.types.Object] = field(default_factory=list)
    mug_halo: bpy.types.Object | None = None


def _make_pulse_pool(
    prefix: str,
    count: int,
    major_r: float,
    minor_r: float,
    hex_color: str,
    strength: float,
    coll: bpy.types.Collection,
) -> list[PulseRing]:
    pool: list[PulseRing] = []
    mesh = make_torus_mesh(f"{prefix}_Mesh", major_r, minor_r, major_seg=48, minor_seg=8)
    for i in range(count):
        mat, _tree, bsdf = _new_material(f"Mat_{prefix}_{i}")
        if hasattr(mat, "surface_render_method"):
            mat.surface_render_method = "BLENDED"
        col = hex_to_rgba(hex_color)
        set_bsdf_input(bsdf, "Base Color", col)
        set_bsdf_input(bsdf, "Emission Color", col)
        set_bsdf_input(bsdf, "Emission Strength", strength)
        set_bsdf_input(bsdf, "Alpha", 0.0)
        obj = bpy.data.objects.new(f"{prefix}_{i}", mesh)
        obj.data.materials.append(mat)
        obj.visible_shadow = False
        link_object(obj, coll)
        set_object_visible(obj, False)
        pool.append(PulseRing(obj=obj, mat=mat, bsdf=bsdf, base_strength=strength))
    return pool


def _make_segment_cylinder(
    name: str,
    p0: Vector,
    p1: Vector,
    radius: float,
    mat: bpy.types.Material,
    coll: bpy.types.Collection,
) -> bpy.types.Object | None:
    delta = p1 - p0
    length = delta.length
    if length < 1e-4:
        return None
    obj = make_cylinder(name, radius, length, tuple((p0 + p1) * 0.5), mat, coll, vertices=8)
    quat = Vector((0.0, 0.0, 1.0)).rotation_difference(delta.normalized())
    obj.rotation_mode = "QUATERNION"
    obj.rotation_quaternion = quat
    obj.visible_shadow = False
    return obj


def build_overlays(
    trajectory: dict[str, Any],
    pal: MaterialPalette,
    mug_obj: bpy.types.Object,
) -> OverlaySystem:
    coll_right = get_or_create_collection("Overlay_Right_LOCI")
    coll_left = get_or_create_collection("Overlay_Left_VLM")
    coll_arc = get_or_create_collection("Overlay_Mug_Arc")

    ov = OverlaySystem(coll_right=coll_right, coll_left=coll_left, coll_arc=coll_arc)

    # 1. Right panel LOCI memory nodes + floor spatial trail ribbon + subtle tethers.
    raw_nodes = list(trajectory.get("memory_nodes", []))
    prev_floor_pt: Vector | None = None
    core_mesh = bpy.data.meshes.new("MemNode_Core_Mesh")
    bm = bmesh.new()
    bmesh.ops.create_icosphere(bm, subdivisions=2, radius=0.036)
    bm.to_mesh(core_mesh)
    bm.free()
    set_smooth_shading(core_mesh, True)
    halo_mesh = make_torus_mesh("MemNode_Halo_Mesh", 0.068, 0.0045, major_seg=28, minor_seg=6)

    for idx, node in enumerate(raw_nodes):
        nx = float(node.get("x", 0.0))
        ny = float(node.get("y", 0.0))
        raw_z = float(node.get("z", 1.15))
        # Ensure nodes float clearly at readable architectural height without burying in floor.
        nz = clamp(raw_z if raw_z >= 0.45 else 1.12, 0.85, 1.58)
        frame_added = int(node.get("frame_added", 0))
        has_mug = bool(node.get("has_mug", False))
        is_update = bool(node.get("is_update", False))

        n_mat = (
            pal.mem_node_mug if has_mug else (pal.mem_node_update if is_update else pal.mem_node)
        )
        grp = create_empty(f"MemNode_{idx}", coll_right, location=(nx, ny, nz))
        core = bpy.data.objects.new(f"MemNode_{idx}_Core", core_mesh)
        core.data.materials.append(n_mat)
        core.visible_shadow = False
        core.parent = grp
        link_object(core, coll_right)

        halo = bpy.data.objects.new(f"MemNode_{idx}_Halo", halo_mesh)
        halo.data.materials.append(n_mat)
        halo.visible_shadow = False
        halo.parent = grp
        link_object(halo, coll_right)

        # Thin vertical tether connecting floating memory node to its spatial floor coordinate.
        tether = make_cylinder(
            f"MemNode_{idx}_Tether",
            0.0020,
            nz - 0.032,
            (0.0, 0.0, -(nz - 0.032) * 0.5),
            pal.trail_cyan,
            coll_right,
            vertices=6,
            parent=grp,
        )
        tether.visible_shadow = False

        set_tree_visible(grp, False)
        ov.memory_nodes.append((node, grp))

        floor_pt = Vector((nx, ny, 0.032))
        if prev_floor_pt is not None and (floor_pt - prev_floor_pt).length < 3.5:
            seg = _make_segment_cylinder(
                f"Trail_Seg_{idx}",
                prev_floor_pt,
                floor_pt,
                0.0085,
                pal.trail_cyan,
                coll_right,
            )
            if seg is not None:
                set_object_visible(seg, False)
                ov.trail_segments.append((frame_added, seg))
        prev_floor_pt = floor_pt

    # 2. Expanding pulse ring pools (thick enough to read crisply even at early scale).
    ov.right_spike_outer = _make_pulse_pool("Spike_Outer", 6, 1.0, 0.032, HEX_CYAN, 7.6, coll_right)
    ov.right_spike_inner = _make_pulse_pool(
        "Spike_Inner", 6, 0.72, 0.028, HEX_GOLD, 9.2, coll_right
    )
    ov.right_match_rings = _make_pulse_pool(
        "Match_Ring", 5, 1.0, 0.034, HEX_EMERALD, 7.2, coll_right
    )
    ov.left_vlm_rings = _make_pulse_pool("Left_VLM_Floor", 8, 1.0, 0.042, HEX_AMBER, 8.8, coll_left)
    ov.left_visor_rings = _make_pulse_pool(
        "Left_VLM_Visor", 8, 0.45, 0.026, HEX_AMBER, 8.4, coll_left
    )

    # 3. Glowing dashed parabolic transfer arc beads (frames 150..209).
    arc_pts = list(trajectory.get("mug_transfer_arc", []))
    bead_mesh = bpy.data.meshes.new("Arc_Bead_Mesh")
    bm_b = bmesh.new()
    bmesh.ops.create_icosphere(bm_b, subdivisions=2, radius=0.024)
    bm_b.to_mesh(bead_mesh)
    bm_b.free()
    set_smooth_shading(bead_mesh, True)
    # Sample ~28 evenly spaced beads across the full arc.
    target_beads = min(28, len(arc_pts))
    for i in range(target_beads):
        src_i = int(round(i / max(target_beads - 1, 1) * (len(arc_pts) - 1)))
        pt = arc_pts[src_i]
        bead = bpy.data.objects.new(f"Arc_Bead_{i}", bead_mesh)
        bead.location = (float(pt[0]), float(pt[1]), float(pt[2]))
        bead.data.materials.append(pal.arc_bead)
        bead.visible_shadow = False
        link_object(bead, coll_arc)
        set_object_visible(bead, False)
        ov.arc_beads.append(bead)

    # 4. Subtle hovering gold halo ring on the mug during Act 2 arrival / hero shot.
    halo = make_torus_object(
        "Mug_Found_Halo",
        0.135,
        0.0085,
        (0.0, 0.0, -MUG_HALF_H + 0.012),
        pal.mug_halo,
        coll_right,
        parent=mug_obj,
        major_seg=42,
        minor_seg=8,
    )
    halo.visible_shadow = False
    set_object_visible(halo, False)
    ov.mug_halo = halo
    return ov


def _apply_ring(
    ring: PulseRing,
    visible: bool,
    location: tuple[float, float, float] = (0.0, 0.0, 0.0),
    scale: float = 1.0,
    fade: float = 0.0,
) -> None:
    if not visible or fade <= 0.01:
        set_object_visible(ring.obj, False)
        return
    set_object_visible(ring.obj, True)
    ring.obj.location = location
    ring.obj.scale = (scale, scale, 1.0)
    set_bsdf_input(ring.bsdf, "Emission Strength", ring.base_strength * fade)
    set_bsdf_input(ring.bsdf, "Alpha", clamp(fade, 0.0, 1.0))


def update_overlays(
    ov: OverlaySystem,
    pal: MaterialPalette,
    trajectory: dict[str, Any],
    frame_idx: int,
    panel: str,
    state: dict[str, Any],
    *,
    is_hero: bool = False,
) -> None:
    act1_end = int(trajectory.get("act1_end", 149))
    trans_end = int(trajectory.get("transition_end", 209))
    fps = float(trajectory.get("fps", 30.0))
    t_s = frame_idx / fps

    # Visor & LED palette swap cleanly between panels (no duplicate geometry).
    # Enforce strict collection-level isolation between left and right overlays.
    is_right = panel == "right"
    ov.coll_right.hide_render = not is_right
    ov.coll_right.hide_viewport = not is_right
    ov.coll_left.hide_render = is_right
    ov.coll_left.hide_viewport = is_right

    visor_hex = HEX_CYAN if is_right else HEX_AMBER
    mug_found = bool(state.get("mug_found", False))
    pulse_boost = 1.0 + (0.35 * (0.5 + 0.5 * math.sin(t_s * 6.5)) if mug_found else 0.0)
    visor_rgba = hex_to_rgba(visor_hex)
    set_bsdf_input(pal.visor_bsdf, "Base Color", visor_rgba)
    set_bsdf_input(pal.visor_bsdf, "Emission Color", visor_rgba)
    set_bsdf_input(pal.visor_bsdf, "Emission Strength", 7.8 * pulse_boost)
    set_bsdf_input(pal.accent_led_bsdf, "Base Color", visor_rgba)
    set_bsdf_input(pal.accent_led_bsdf, "Emission Color", visor_rgba)
    set_bsdf_input(pal.accent_led_bsdf, "Emission Strength", 4.8 * pulse_boost)

    # Clear all dynamic pulse pools first.
    for pool in (
        ov.right_spike_outer,
        ov.right_spike_inner,
        ov.right_match_rings,
        ov.left_vlm_rings,
        ov.left_visor_rings,
    ):
        for r in pool:
            set_object_visible(r.obj, False)

    # Right panel: LOCI memory nodes, spatial trail, novelty spikes & match ticks.
    if is_right:
        for node, grp in ov.memory_nodes:
            f_add = int(node.get("frame_added", 0))
            if frame_idx >= f_add:
                set_tree_visible(grp, True)
                grow = smoothstep((frame_idx - f_add) / 8.0)
                bob = math.sin(t_s * 2.2 + f_add * 0.37) * 0.025
                base_z = clamp(
                    float(node.get("z", 1.15)) if float(node.get("z", 1.15)) >= 0.45 else 1.12,
                    0.85,
                    1.58,
                )
                grp.location = (float(node.get("x", 0.0)), float(node.get("y", 0.0)), base_z + bob)
                grp.scale = (grow, grow, grow)
            else:
                set_tree_visible(grp, False)
        for f_add, seg in ov.trail_segments:
            set_object_visible(seg, frame_idx >= f_add)

        spikes = [
            ev
            for ev in trajectory.get("novelty_pulses_right", [])
            if ev.get("event_type") in ("missing_mug", "found_mug")
        ]
        matches = [
            ev
            for ev in trajectory.get("novelty_pulses_right", [])
            if ev.get("event_type") == "match"
        ]
        s_idx = 0
        for ev in spikes:
            age = frame_idx - int(ev.get("frame", -999))
            dur = 52 if ev.get("event_type") == "found_mug" else 42
            if 0 <= age < dur and s_idx < len(ov.right_spike_outer):
                p = age / dur
                ease = 1.0 - (1.0 - p) ** 2.4
                fade = (1.0 - p) ** 1.35
                ev_x, ev_y = float(ev.get("x", 0.0)), float(ev.get("y", 0.0))
                ev_z = max(float(ev.get("z", 0.04)), 0.04)
                max_r = 1.45 if ev.get("event_type") == "found_mug" else 1.18
                _apply_ring(
                    ov.right_spike_outer[s_idx],
                    True,
                    (ev_x, ev_y, 0.042 + 0.14 * ease),
                    lerp(0.26, max_r, ease),
                    fade,
                )
                _apply_ring(
                    ov.right_spike_inner[s_idx],
                    True,
                    (ev_x, ev_y, clamp(ev_z + 0.12 * ease, 0.06, 1.05)),
                    lerp(0.20, max_r * 0.72, ease),
                    fade * 0.95,
                )
                s_idx += 1

        # On hero still and arrival frame 0, show tasteful dual cyan/gold rings framing the mug.
        if (is_hero or (mug_found and s_idx == 0)) and s_idx == 0:
            mug_pt = trajectory.get("mug_xyz", [[7.45, 5.55, 0.825]])[frame_idx]
            mx, my = float(mug_pt[0]), float(mug_pt[1])
            _apply_ring(ov.right_spike_outer[0], True, (mx, my, 0.785), 0.34, 0.88)
            _apply_ring(
                ov.right_spike_inner[0],
                True,
                (float(state["x"]), float(state["y"]), 0.045),
                0.68,
                0.76,
            )

        m_idx = 0
        for ev in matches:
            age = frame_idx - int(ev.get("frame", -999))
            dur = 22
            if 0 <= age < dur and m_idx < len(ov.right_match_rings):
                p = age / dur
                ease = 1.0 - (1.0 - p) ** 2.0
                fade = (1.0 - p) ** 1.4
                _apply_ring(
                    ov.right_match_rings[m_idx],
                    True,
                    (float(ev.get("x", 0.0)), float(ev.get("y", 0.0)), 0.036),
                    lerp(0.16, 0.60, ease),
                    fade * 0.85,
                )
                m_idx += 1

        if ov.mug_halo is not None:
            show_halo = mug_found or is_hero
            set_object_visible(ov.mug_halo, show_halo)
            if show_halo:
                pulse = 0.88 + 0.14 * math.sin(t_s * 5.0)
                ov.mug_halo.scale = (pulse, pulse, 1.0)
                set_bsdf_input(pal.mug_halo_bsdf, "Emission Strength", 5.8 * pulse)
                set_bsdf_input(pal.mug_halo_bsdf, "Alpha", 0.92)
    else:
        for _node, grp in ov.memory_nodes:
            set_tree_visible(grp, False)
        for _f_add, seg in ov.trail_segments:
            set_object_visible(seg, False)
        if ov.mug_halo is not None:
            set_object_visible(ov.mug_halo, False)

        # Left panel: expanding amber VLM scan pulse rings.
        pulses = list(trajectory.get("vlm_pulses_left", []))
        v_idx = 0
        for ev in pulses:
            age = frame_idx - int(ev.get("frame", -999))
            dur = 26
            if 0 <= age < dur and v_idx < len(ov.left_vlm_rings):
                p = age / dur
                ease = 1.0 - (1.0 - p) ** 2.0
                fade = (1.0 - p) ** 1.15
                ex, ey = float(ev.get("x", 0.0)), float(ev.get("y", 0.0))
                _apply_ring(
                    ov.left_vlm_rings[v_idx],
                    True,
                    (ex, ey, 0.048),
                    lerp(0.36, 1.12, ease),
                    fade * 0.94,
                )
                _apply_ring(
                    ov.left_visor_rings[v_idx],
                    True,
                    (ex, ey, 1.16),
                    lerp(0.45, 1.38, ease),
                    fade * 0.78,
                )
                v_idx += 1

    # Between-acts glowing parabolic transfer arc beads (shown on both panels!).
    show_arc = (act1_end < frame_idx <= trans_end + 14) and len(ov.arc_beads) > 0
    if show_arc:
        trans_span = max(trans_end - act1_end, 1)
        progress = clamp((frame_idx - act1_end) / trans_span, 0.0, 1.0)
        fade = (
            1.0 if frame_idx <= trans_end else 1.0 - clamp((frame_idx - trans_end) / 14.0, 0.0, 1.0)
        )
        set_bsdf_input(pal.arc_bead_bsdf, "Emission Strength", 4.2 * fade)
        set_bsdf_input(pal.arc_bead_bsdf, "Alpha", fade)
        n_beads = len(ov.arc_beads)
        for i, bead in enumerate(ov.arc_beads):
            u = i / max(n_beads - 1, 1)
            set_object_visible(bead, u <= progress + 0.04 and fade > 0.02)
            if u <= progress + 0.04:
                near = math.exp(-(((u - progress) * 7.5) ** 2))
                s_val = lerp(0.75, 1.45, near) * (0.4 + 0.6 * fade)
                bead.scale = (s_val, s_val, s_val)
    else:
        for bead in ov.arc_beads:
            set_object_visible(bead, False)


# ---------------------------------------------------------------------------
# Lighting, World Sky (MULTIPLE_SCATTERING), Camera & Blender 5.3.1 Compositor
# ---------------------------------------------------------------------------


def setup_world_and_lighting() -> None:
    coll = get_or_create_collection("Lighting")

    world = bpy.data.worlds.new("Loft_World")
    bpy.context.scene.world = world
    tree = world.node_tree
    nodes = tree.nodes
    links = tree.links
    nodes.clear()

    sky = nodes.new("ShaderNodeTexSky")
    # Blender 5.3.1 removed 'NISHITA'; 'MULTIPLE_SCATTERING' is the physical sky model.
    sky.sky_type = "MULTIPLE_SCATTERING"
    sky.sun_disc = True
    sky.sun_elevation = math.radians(19.0)
    # Shine golden daylight from West-Southwest diagonally through the floor-to-ceiling West window.
    sky.sun_rotation = math.radians(-112.0)
    sky.sun_intensity = 0.75
    sky.air_density = 1.25
    sky.ozone_density = 1.4

    bg = nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = 0.075
    out = nodes.new("ShaderNodeOutputWorld")
    links.new(sky.outputs["Color"], bg.inputs["Color"])
    links.new(bg.outputs["Background"], out.inputs["Surface"])

    def _add_area_light(
        name: str,
        loc: tuple[float, float, float],
        target: tuple[float, float, float],
        energy: float,
        color: tuple[float, float, float],
        size_x: float,
        size_y: float,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="AREA")
        ldata.energy = energy
        ldata.color = color
        ldata.shape = "RECTANGLE"
        ldata.size = size_x
        ldata.size_y = size_y
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        direction = Vector(target) - Vector(loc)
        lobj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
        return link_object(lobj, coll)

    def _add_point_light(
        name: str,
        loc: tuple[float, float, float],
        energy: float,
        color: tuple[float, float, float],
        radius: float = 0.14,
    ) -> bpy.types.Object:
        ldata = bpy.data.lights.new(name=name, type="POINT")
        ldata.energy = energy
        ldata.color = color
        ldata.shadow_soft_size = radius
        lobj = bpy.data.objects.new(name=name, object_data=ldata)
        lobj.location = loc
        return link_object(lobj, coll)

    # Golden directional sunlight raking through the West window onto Island & Desk.
    sun_data = bpy.data.lights.new(name="Sun_Key", type="SUN")
    sun_data.energy = 2.0
    sun_data.color = (1.0, 0.90, 0.76)
    sun_data.angle = math.radians(1.5)
    sun_obj = bpy.data.objects.new(name="Sun_Key", object_data=sun_data)
    sun_obj.location = (-4.0, 1.5, 4.8)
    sun_dir = Vector((5.8, 5.2, 0.6)) - sun_obj.location
    sun_obj.rotation_euler = sun_dir.to_track_quat("-Z", "Y").to_euler()
    link_object(sun_obj, coll)

    # Warm daylight portal fill just outside the West loft window.
    _add_area_light(
        "Area_Window_Portal",
        (-0.45, 4.0, 1.85),
        (5.5, 4.4, 0.75),
        energy=145.0,
        color=(1.0, 0.93, 0.82),
        size_x=5.6,
        size_y=2.3,
    )

    # Soft cool architectural skylight fill from open South-East cutaway side.
    _add_area_light(
        "Area_Cool_Skylight",
        (8.6, -2.6, 5.8),
        (4.8, 4.6, 0.8),
        energy=105.0,
        color=(0.78, 0.88, 1.0),
        size_x=8.5,
        size_y=5.5,
    )

    # Gentle overhead warm interior bounce (lifts walnut bookcase & robot joints cleanly).
    _add_area_light(
        "Area_Top_Bounce",
        (5.0, 4.2, 4.6),
        (5.0, 4.8, 0.5),
        energy=62.0,
        color=(1.0, 0.96, 0.90),
        size_x=6.8,
        size_y=5.2,
    )

    # Practical warm 2900 K accents under Kitchen, Dining, and Home Office fixtures.
    _add_point_light("Light_Kitchen_Pendant", (2.6, 5.7, 2.25), 62.0, (1.0, 0.82, 0.58), 0.28)
    _add_point_light("Light_Dining_TableLamp", (7.14, 2.18, 1.08), 38.0, (1.0, 0.80, 0.54), 0.16)
    _add_point_light("Light_Office_Lamp", (7.08, 5.80, 1.12), 68.0, (1.0, 0.85, 0.64), 0.16)
    _add_point_light("Light_Lounge_Arc", (1.55, 1.29, 1.56), 44.0, (1.0, 0.80, 0.55), 0.18)


def setup_compositor(scene: bpy.types.Scene) -> None:
    """Configure Blender 5.3.1 node-group compositor with subtle Fog Glow optical bloom."""
    ng = bpy.data.node_groups.new("Comp", "CompositorNodeTree")
    ng.interface.new_socket(name="Image", in_out="OUTPUT", socket_type="NodeSocketColor")
    scene.compositing_node_group = ng

    rl = ng.nodes.new("CompositorNodeRLayers")
    glare = ng.nodes.new("CompositorNodeGlare")
    out = ng.nodes.new("NodeGroupOutput")

    glare.inputs["Type"].default_value = "Fog Glow"
    glare.inputs["Quality"].default_value = "Medium"
    glare.inputs["Threshold"].default_value = 1.85
    glare.inputs["Smoothness"].default_value = 0.20
    glare.inputs["Strength"].default_value = 0.16
    glare.inputs["Size"].default_value = 0.50

    ng.links.new(rl.outputs["Image"], glare.inputs["Image"])
    ng.links.new(glare.outputs["Image"], out.inputs["Image"])


def setup_camera() -> bpy.types.Object:
    coll = get_or_create_collection("Camera")
    cam_data = bpy.data.cameras.new(name="Main_Camera")
    cam_data.lens = 27.0
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.1
    cam_data.clip_end = 120.0
    cam_obj = bpy.data.objects.new(name="Main_Camera", object_data=cam_data)
    bpy.context.scene.camera = cam_obj
    return link_object(cam_obj, coll)


def _aim_camera(cam_obj: bpy.types.Object, eye: Vector, target: Vector, lens_mm: float) -> None:
    cam_obj.location = eye
    cam_obj.data.lens = lens_mm
    direction = target - eye
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


def _compute_panel_cam_pose(
    trajectory: dict[str, Any],
    frame_idx: int,
    state: dict[str, Any],
    panel: str,
) -> tuple[Vector, Vector, float]:
    act1_end = int(trajectory.get("act1_end", 149))
    trans_end = int(trajectory.get("transition_end", 209))
    rx, ry = float(state.get("x", 5.0)), float(state.get("y", 4.0))
    mug_xyz = trajectory.get("mug_xyz", [[2.85, 5.65, 0.985]])[frame_idx]
    mx, my, mz = float(mug_xyz[0]), float(mug_xyz[1]), float(mug_xyz[2])

    # Act 1: wide elevated architectural loft shot gently following robot.
    loft_center = Vector((4.8, 4.1, 0.85))
    act1_target = lerp_vec(loft_center, Vector((rx, ry, 0.82)), 0.42)
    act1_eye = Vector((clamp(act1_target.x + 1.0, 4.2, 7.6), -2.45, 4.85))

    # Transition: centered wide showcase framing both Island (left) and Office Desk (right).
    trans_eye = Vector((5.15, -2.55, 5.05))
    trans_target = Vector((5.05, 4.75, 0.88))

    # Act 2: closer 3/4 follow framing humanoid + room target + mug sightline.
    follow_target = Vector((lerp(rx, mx, 0.28), lerp(ry, my, 0.28), 0.78))
    if panel == "right" and bool(state.get("mug_found", False)):
        # Crisp East-side 3/4 payoff framing looking West-North-West across loft:
        # G1 cyan visor profile + glossy terracotta mug + walnut desk + sunlit kitchen island
        # & West window in background — ZERO dark horizon void!
        found_target = Vector((lerp(rx, mx, 0.52) - 0.25, lerp(ry, my, 0.52) + 0.15, max(0.84, mz)))
        found_eye = Vector((8.95, 3.85, 2.08))
        act2_target = found_target
        act2_eye = found_eye
        act2_lens = 28.0
    else:
        act2_target = follow_target
        act2_eye = Vector((clamp(rx + 0.65, 3.2, 8.8), clamp(ry - 5.15, -2.35, 1.35), 3.65))
        act2_lens = 27.5

    if frame_idx <= act1_end:
        return act1_eye, act1_target, 26.0
    if frame_idx <= act1_end + 18:
        w = smoothstep((frame_idx - act1_end) / 18.0)
        return (
            lerp_vec(act1_eye, trans_eye, w),
            lerp_vec(act1_target, trans_target, w),
            lerp(26.0, 25.0, w),
        )
    if frame_idx <= trans_end:
        return trans_eye, trans_target, 25.0
    if frame_idx <= trans_end + 28:
        w = smoothstep((frame_idx - trans_end) / 28.0)
        return (
            lerp_vec(trans_eye, act2_eye, w),
            lerp_vec(trans_target, act2_target, w),
            lerp(25.0, act2_lens, w),
        )
    return act2_eye, act2_target, act2_lens


def update_camera_for_frame(
    cam_obj: bpy.types.Object,
    trajectory: dict[str, Any],
    frame_idx: int,
    panel: str,
    *,
    is_hero: bool = False,
) -> None:
    if is_hero:
        # Locked magazine-cover 3/4 establishing angle: cyan G1 + glowing terracotta mug on desk +
        # cyan memory trail sweeping back to marble kitchen island & sunlit West loft window.
        eye = Vector((5.95, 0.65, 2.68))
        target = Vector((5.42, 5.48, 0.94))
        _aim_camera(cam_obj, eye, target, 24.0)
        return

    # Exponential-like smoothing over short window to eliminate any camera snap on mug_found.
    states = trajectory[panel]
    n_frames = len(states)
    win = range(max(0, frame_idx - 10), min(n_frames, frame_idx + 1))
    eye_acc = Vector((0.0, 0.0, 0.0))
    tgt_acc = Vector((0.0, 0.0, 0.0))
    lens_acc = 0.0
    w_sum = 0.0
    for idx in win:
        w = math.exp(-(((frame_idx - idx) / 4.8) ** 2))
        e, t, ln = _compute_panel_cam_pose(trajectory, idx, states[idx], panel)
        eye_acc += e * w
        tgt_acc += t * w
        lens_acc += ln * w
        w_sum += w
    _aim_camera(cam_obj, eye_acc / w_sum, tgt_acc / w_sum, lens_acc / w_sum)


# ---------------------------------------------------------------------------
# Render Engine Setup (Verified Blender 5.3.1 APIs)
# ---------------------------------------------------------------------------


def configure_render_engine(
    scene: bpy.types.Scene,
    engine: str,
    width: int,
    height: int,
    samples: int | None,
) -> None:
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.use_sequencer = False
    scene.render.use_compositing = True
    scene.render.threads_mode = "AUTO"

    scene.render.image_settings.media_type = "IMAGE"
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.render.image_settings.compression = 15

    scene.view_settings.view_transform = "AgX"
    try:
        scene.view_settings.look = "AgX - Medium High Contrast"
    except TypeError:
        scene.view_settings.look = "None"
    scene.view_settings.exposure = -0.58

    if engine == "cycles":
        scene.render.engine = "CYCLES"
        prefs = bpy.context.preferences.addons["cycles"].preferences
        prefs.compute_device_type = "METAL"
        prefs.get_devices()
        for dev in prefs.devices:
            dev.use = dev.type == "METAL"
        scene.cycles.device = "GPU"
        scene.cycles.samples = samples if samples is not None else 96
        scene.cycles.use_adaptive_sampling = True
        scene.cycles.adaptive_threshold = 0.025
        scene.cycles.use_denoising = True
        scene.cycles.denoiser = "OPENIMAGEDENOISE"
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
        scene.render.use_persistent_data = True
        scene.cycles.max_bounces = 8
        scene.cycles.diffuse_bounces = 4
        scene.cycles.glossy_bounces = 4
        scene.cycles.transmission_bounces = 6
        scene.cycles.transparent_max_bounces = 8
    else:
        scene.render.engine = "BLENDER_EEVEE"
        ee = scene.eevee
        ee.use_raytracing = True
        ee.ray_tracing_method = "SCREEN"
        ee.use_fast_gi = True
        ee.fast_gi_method = "GLOBAL_ILLUMINATION"
        ee.fast_gi_resolution = "2"
        ee.use_shadows = True
        ee.shadow_pool_size = "512"
        ee.gi_cubemap_resolution = "512"
        ee.gi_irradiance_pool_size = "256"
        ee.shadow_ray_count = 2
        ee.shadow_step_count = 8
        ee.taa_render_samples = samples if samples is not None else 16
        rto = ee.ray_tracing_options
        rto.resolution_scale = "2"
        rto.use_denoise = True
        rto.denoise_spatial = True
        rto.denoise_temporal = True


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


def update_scene_frame(
    trajectory: dict[str, Any],
    rig: HumanoidRig,
    mug_obj: bpy.types.Object,
    ov: OverlaySystem,
    pal: MaterialPalette,
    cam_obj: bpy.types.Object,
    frame_idx: int,
    panel: str,
    *,
    is_hero: bool = False,
) -> None:
    states = trajectory[panel]
    idx = clamp(frame_idx, 0, len(states) - 1)
    idx_i = int(idx)
    state = states[idx_i]
    fps = float(trajectory.get("fps", 30.0))

    mug_xyz = trajectory["mug_xyz"][idx_i]
    mug_obj.location = (float(mug_xyz[0]), float(mug_xyz[1]), float(mug_xyz[2]))
    # Subtle fixed rotation so the D-handle catches sunlight nicely.
    mug_obj.rotation_euler = Euler((0.0, 0.0, math.radians(-38.0)), "XYZ")

    pose_humanoid(rig, state, t_s=idx_i / fps)
    update_overlays(ov, pal, trajectory, idx_i, panel, state, is_hero=is_hero)
    update_camera_for_frame(cam_obj, trajectory, idx_i, panel, is_hero=is_hero)


def find_hero_frame(trajectory: dict[str, Any]) -> int:
    """Pick the first frame right after right humanoid finds the relocated mug (or frame 435)."""
    right_states = trajectory.get("right", [])
    for st in right_states:
        if bool(st.get("mug_found", False)):
            return min(int(st.get("frame", 435)) + 6, len(right_states) - 1)
    return min(435, max(len(right_states) - 1, 0))


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    if argv is None:
        raw = sys.argv
        argv = raw[raw.index("--") + 1 :] if "--" in raw else []

    parser = argparse.ArgumentParser(
        description="Render Unitree G1 'Where is the mug?' demo in Blender 5.3.1 PBR."
    )
    parser.add_argument(
        "--trajectory",
        type=Path,
        default=DEFAULT_TRAJECTORY,
        help="Path to trajectory.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Base output directory for renders",
    )
    parser.add_argument(
        "--panel",
        choices=("left", "right", "both"),
        default="both",
        help="Which panel(s) to render (builds loft once in memory for 'both')",
    )
    parser.add_argument(
        "--engine",
        choices=("eevee", "cycles"),
        default=None,
        help="Render engine override (defaults: eevee for sequence/preview, cycles for --hero)",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=None,
        help="Sample count override (defaults: 16 EEVEE, 96 Cycles)",
    )
    parser.add_argument(
        "--preview-frame",
        type=int,
        default=None,
        help="Render a single diagnostic frame to output/preview_frame.png",
    )
    parser.add_argument(
        "--hero",
        action="store_true",
        help="Render 1920x1080 hero establishing still to output/humanoid_mug_hero.png",
    )
    parser.add_argument("--start", type=int, default=0, help="Start frame (inclusive)")
    parser.add_argument(
        "--end", type=int, default=None, help="End frame (inclusive, default act2_end)"
    )
    parser.add_argument("--width", type=int, default=None, help="Frame width override")
    parser.add_argument("--height", type=int, default=None, help="Frame height override")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t_start = time.perf_counter()

    traj_path = args.trajectory.resolve()
    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    with traj_path.open("r", encoding="utf-8") as fh:
        trajectory: dict[str, Any] = json.load(fh)

    is_hero = bool(args.hero)
    is_preview = args.preview_frame is not None

    engine = args.engine if args.engine is not None else ("cycles" if is_hero else "eevee")
    default_w = 1920 if is_hero else 640
    default_h = 1080 if is_hero else 720
    width = int(args.width) if args.width is not None else default_w
    height = int(args.height) if args.height is not None else default_h

    scene = reset_scene()
    pal = build_palette()
    build_loft(trajectory, pal)
    mug_coll = get_or_create_collection("Hero_Prop")
    mug_obj = build_terracotta_mug(pal, mug_coll)
    rig = build_humanoid(pal)
    ov = build_overlays(trajectory, pal, mug_obj)
    setup_world_and_lighting()
    setup_compositor(scene)
    cam_obj = setup_camera()
    configure_render_engine(scene, engine, width, height, args.samples)

    build_s = time.perf_counter() - t_start
    print(f"[blender_render] Scene built in {build_s:.2f}s | engine={engine} | {width}x{height}")

    if is_hero:
        hero_frame = find_hero_frame(trajectory)
        out_path = out_dir / "humanoid_mug_hero.png"
        t0 = time.perf_counter()
        update_scene_frame(
            trajectory, rig, mug_obj, ov, pal, cam_obj, hero_frame, "right", is_hero=True
        )
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter() - t0
        print(f"[blender_render] Hero frame {hero_frame} -> {out_path} in {elapsed:.2f}s")
        return 0

    if is_preview:
        preview_panel = "right" if args.panel == "both" else args.panel
        frame_idx = int(args.preview_frame)
        out_path = out_dir / "preview_frame.png"
        t0 = time.perf_counter()
        update_scene_frame(
            trajectory, rig, mug_obj, ov, pal, cam_obj, frame_idx, preview_panel, is_hero=False
        )
        scene.render.filepath = str(out_path)
        bpy.ops.render.render(write_still=True)
        elapsed = time.perf_counter() - t0
        print(
            f"[blender_render] Preview frame {frame_idx} ({preview_panel}) -> {out_path} "
            f"in {elapsed:.2f}s"
        )
        return 0

    act2_end = int(trajectory.get("act2_end", 659))
    start_f = max(0, int(args.start))
    end_f = act2_end if args.end is None else min(act2_end, int(args.end))
    panels = ["left", "right"] if args.panel == "both" else [args.panel]

    total_frames = (end_f - start_f + 1) * len(panels)
    rendered = 0
    seq_t0 = time.perf_counter()
    for panel in panels:
        panel_dir = out_dir / f"frames_{panel}"
        panel_dir.mkdir(parents=True, exist_ok=True)
        p_t0 = time.perf_counter()
        for f_idx in range(start_f, end_f + 1):
            update_scene_frame(
                trajectory, rig, mug_obj, ov, pal, cam_obj, f_idx, panel, is_hero=False
            )
            scene.render.filepath = str(panel_dir / f"{f_idx:04d}.png")
            bpy.ops.render.render(write_still=True)
            rendered += 1
            if rendered % 60 == 0 or rendered == total_frames:
                elapsed = time.perf_counter() - seq_t0
                rate = elapsed / max(rendered, 1)
                eta = rate * (total_frames - rendered)
                print(
                    f"[blender_render] {panel} frame {f_idx:04d} "
                    f"({rendered}/{total_frames}) | {rate:.3f}s/f | ETA {eta:.1f}s"
                )
        p_elapsed = time.perf_counter() - p_t0
        print(f"[blender_render] Finished panel '{panel}' in {p_elapsed:.2f}s")

    total_s = time.perf_counter() - t_start
    print(f"[blender_render] Done: {rendered} frames rendered in {total_s:.2f}s total")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
