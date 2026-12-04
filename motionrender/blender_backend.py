from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path

import bpy
import numpy as np

from .skeletons import SkeletonSpec


SCENE_INITIALIZED = False
CHAIN_COLORS = [
    (0.35, 0.0357, 0.0349, 1.0),
    (0.65, 0.175, 0.0043, 1.0),
    (0.0349, 0.35, 0.0349, 1.0),
    (0.018, 0.059, 0.6, 1.0),
    (0.032, 0.325, 0.421, 1.0),
    (0.3, 0.3, 0.3, 1.0),
]
JOINT_ROLE_COLORS = {
    "torso": (0.14, 0.03, 0.22, 1.0),
    "left_arm": (0.30, 0.02, 0.04, 1.0),
    "right_arm": (0.40, 0.25, 0.02, 1.0),
    "left_leg": (0.03, 0.17, 0.05, 1.0),
    "right_leg": (0.02, 0.09, 0.27, 1.0),
}
SEQUENCE_FADE_COLOR = (0.76, 0.79, 0.85, 1.0)

PALETTE_ENDPOINTS = {
    "Blues": ((0.70, 0.82, 0.95, 1.0), (0.12, 0.32, 0.61, 1.0)),
    "Oranges": ((0.94, 0.62, 0.22, 1.0), (0.65, 0.21, 0.01, 1.0)),
    "Greens": ((0.74, 0.90, 0.70, 1.0), (0.09, 0.45, 0.18, 1.0)),
    "Reds": ((0.98, 0.76, 0.74, 1.0), (0.67, 0.16, 0.16, 1.0)),
    "Purples": ((0.86, 0.79, 0.92, 1.0), (0.39, 0.25, 0.64, 1.0)),
    "Greys": ((0.88, 0.88, 0.88, 1.0), (0.25, 0.25, 0.25, 1.0)),
}

SINGLE_COLORS = {
    "Blues": (0.12, 0.32, 0.61, 1.0),
    "Oranges": (0.65, 0.21, 0.01, 1.0),
    "Greens": (0.09, 0.45, 0.18, 1.0),
    "Reds": (0.67, 0.16, 0.16, 1.0),
    "Purples": (0.39, 0.25, 0.64, 1.0),
    "Greys": (0.25, 0.25, 0.25, 1.0),
}


def lerp_color(color_a, color_b, fraction):
    return tuple(
        float(color_a[index] + (color_b[index] - color_a[index]) * fraction)
        for index in range(len(color_a))
    )


def resolve_palette(name: str):
    return PALETTE_ENDPOINTS.get(name, PALETTE_ENDPOINTS["Oranges"])


def resolve_single_color(name: str):
    return SINGLE_COLORS.get(name, SINGLE_COLORS["Oranges"])


def clear_material(material):
    if material.node_tree:
        material.node_tree.links.clear()
        material.node_tree.nodes.clear()


def colored_material_diffuse_bsdf(r, g, b, a=1.0, roughness=0.127451):
    material = bpy.data.materials.new(name="body")
    material.use_nodes = True
    clear_material(material)
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    output = nodes.new(type="ShaderNodeOutputMaterial")
    diffuse = nodes.new(type="ShaderNodeBsdfDiffuse")
    diffuse.inputs["Color"].default_value = (r, g, b, a)
    diffuse.inputs["Roughness"].default_value = roughness
    links.new(diffuse.outputs["BSDF"], output.inputs["Surface"])
    return material


def colored_material_principled(
    r,
    g,
    b,
    a=1.0,
    roughness=0.16,
    specular=0.50,
    metallic=0.0,
    saturation_factor=1.05,
):
    material = bpy.data.materials.new(name="body_principled")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    links = material.node_tree.links
    output = nodes.get("Material Output") or nodes.new(type="ShaderNodeOutputMaterial")
    shader = nodes.get("Principled BSDF") or nodes.new(type="ShaderNodeBsdfPrincipled")
    shader.inputs["Base Color"].default_value = (
        min(r * saturation_factor, 1.0),
        min(g * saturation_factor, 1.0),
        min(b * saturation_factor, 1.0),
        a,
    )
    shader.inputs["Roughness"].default_value = roughness
    shader.inputs["Metallic"].default_value = metallic
    if "Specular" in shader.inputs:
        shader.inputs["Specular"].default_value = specular
    elif "Specular IOR Level" in shader.inputs:
        shader.inputs["Specular IOR Level"].default_value = specular
    if not any(link.from_node == shader and link.to_node == output for link in links):
        links.new(shader.outputs["BSDF"], output.inputs["Surface"])
    return material


def body_material(r, g, b, a=1.0):
    return colored_material_diffuse_bsdf(r, g, b, a=a)


def joint_material(r, g, b, a=1.0):
    return colored_material_principled(r, g, b, a=a, roughness=0.16, specular=0.50, saturation_factor=1.0)


def floor_material(color=(0.2, 0.2, 0.2, 1.0)):
    return colored_material_diffuse_bsdf(
        color[0], color[1], color[2], a=color[3], roughness=0.127451
    )


def delete_matching_objects(prefixes):
    if not isinstance(prefixes, list):
        prefixes = [prefixes]
    bpy.ops.object.select_all(action="DESELECT")
    for obj in bpy.context.scene.objects:
        for prefix in prefixes:
            if obj.name.startswith(prefix) or obj.name.endswith(prefix):
                obj.select_set(True)
                break
    if bpy.context.selected_objects:
        bpy.ops.object.delete()
    bpy.ops.object.select_all(action="DESELECT")


def load_numpy_vertices_into_blender(vertices, faces, name, material):
    class ndarray_pydata(np.ndarray):
        def __bool__(self):
            return len(self) > 0

    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(vertices.tolist(), [], faces.view(ndarray_pydata))
    mesh.validate()

    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    bpy.ops.object.select_all(action="DESELECT")
    obj.select_set(True)
    obj.active_material = material
    bpy.context.view_layer.objects.active = obj
    bpy.ops.object.shade_smooth()
    bpy.ops.object.select_all(action="DESELECT")


def setup_renderer(accelerator="gpu", device_ids=(0,), samples=64):
    bpy.context.scene.render.engine = "CYCLES"
    bpy.data.scenes[0].render.engine = "CYCLES"

    bpy.context.scene.cycles.device = "CPU"
    try:
        if accelerator.lower() == "gpu":
            addon = bpy.context.preferences.addons["cycles"].preferences
            addon.compute_device_type = "CUDA"
            bpy.context.scene.cycles.device = "GPU"
            addon.get_devices()
            gpu_devices = [device for device in addon.devices if device.type == "CUDA"]
            for device in addon.devices:
                device.use = False
            selected = [device for index, device in enumerate(gpu_devices) if index in set(device_ids)]
            if not selected:
                bpy.context.scene.cycles.device = "CPU"
                print("[info] Requested CUDA render devices are unavailable; using CPU.")
            for device in selected:
                device.use = True
    except Exception:
        bpy.context.scene.cycles.device = "CPU"

    bpy.context.scene.cycles.use_denoising = True
    if hasattr(bpy.context.scene.render, "tile_x"):
        bpy.context.scene.render.tile_x = 256
        bpy.context.scene.render.tile_y = 256
    bpy.context.scene.cycles.samples = samples


def ensure_scene(res="high", accelerator="gpu", device_ids=(0,), transparent_bg=True, samples=64):
    global SCENE_INITIALIZED

    scene = bpy.data.scenes["Scene"]
    resolutions = {
        "low": (320, 256),
        "med": (640, 512),
        "high": (1280, 1024),
        "ultra": (2560, 2048),
    }
    scene.render.resolution_x, scene.render.resolution_y = resolutions[res]
    scene.render.film_transparent = transparent_bg

    world = bpy.data.worlds["World"]
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs[0].default_value[:3] = (1.0, 1.0, 1.0)
    bg.inputs[1].default_value = 1.0

    if SCENE_INITIALIZED:
        setup_renderer(accelerator=accelerator, device_ids=device_ids, samples=samples)
        return

    if "Cube" in bpy.data.objects:
        bpy.data.objects["Cube"].select_set(True)
        bpy.ops.object.delete()

    if "Camera" not in bpy.data.objects:
        bpy.ops.object.camera_add()
        bpy.context.object.name = "Camera"

    if "Sun" not in bpy.data.objects:
        bpy.ops.object.light_add(type="SUN", align="WORLD", location=(0, 0, 0))
        bpy.context.object.name = "Sun"
    bpy.data.objects["Sun"].data.energy = 1.5

    setup_renderer(accelerator=accelerator, device_ids=device_ids, samples=samples)
    SCENE_INITIALIZED = True


def render_current_frame(path: Path):
    bpy.context.scene.render.filepath = str(path)
    bpy.ops.render.render(use_viewport=True, write_still=True)


def plot_floor(data, big_plane=False):
    minx, miny, _ = data.min(axis=(0, 1))
    maxx, maxy, _ = data.max(axis=(0, 1))
    location = ((maxx + minx) / 2, (maxy + miny) / 2, 0)
    scale = (1.08 * (maxx - minx) / 2, 1.08 * (maxy - miny) / 2, 1)

    bpy.ops.mesh.primitive_plane_add(size=2, location=location)
    bpy.ops.transform.resize(
        value=scale,
        orient_type="GLOBAL",
        orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
        orient_matrix_type="GLOBAL",
    )
    obj = bpy.data.objects["Plane"]
    obj.name = "SmallPlane"
    obj.data.name = "SmallPlane"
    obj.active_material = floor_material(color=(0.2, 0.2, 0.2, 1))

    if big_plane:
        bpy.ops.mesh.primitive_plane_add(
            size=2,
            location=((maxx + minx) / 2, (maxy + miny) / 2, -0.01),
        )
        bpy.ops.transform.resize(
            value=[2 * value for value in scale],
            orient_type="GLOBAL",
            orient_matrix=((1, 0, 0), (0, 1, 0), (0, 0, 1)),
            orient_matrix_type="GLOBAL",
        )
        obj = bpy.data.objects["Plane"]
        obj.name = "BigPlane"
        obj.data.name = "BigPlane"
        obj.active_material = floor_material(color=(0.1, 0.1, 0.1, 1))


def get_extent(data: np.ndarray) -> np.ndarray:
    return data.max(axis=0) - data.min(axis=0)


class Camera:
    def __init__(
        self,
        first_root,
        mode,
        is_mesh,
        body_extent,
        scene_extent,
        camera_lens=None,
        camera_distance_scale=1.0,
        camera_height_offset=0.0,
    ):
        camera = bpy.data.objects["Camera"]
        base_location = np.array([7.36, -6.93, 5.6 if is_mesh else 5.2], dtype=float)
        base_lens = {
            "sequence": 65 if is_mesh else 85,
            "frame": 130 if is_mesh else 85,
            "video": 110 if is_mesh else 85,
        }[mode]

        height_ref = 1.7 if is_mesh else 1.6
        width_ref = 0.9 if is_mesh else 0.9
        body_scale = max(body_extent[2] / height_ref, body_extent[0] / width_ref, body_extent[1] / width_ref, 1.0)
        if mode == "sequence":
            motion_scale = max(scene_extent[0] / 3.0, scene_extent[1] / 3.0, scene_extent[2] / height_ref, 1.0)
            scale = max(body_scale, motion_scale)
        else:
            scale = body_scale
        scale *= max(camera_distance_scale, 1e-3)

        camera.location.x = base_location[0] * scale + first_root[0]
        camera.location.y = base_location[1] * scale + first_root[1]
        camera.location.z = base_location[2] * scale + camera_height_offset

        if camera_lens is not None:
            camera.data.lens = camera_lens
        else:
            min_lens = 24 if mode != "frame" else 35
            camera.data.lens = max(min_lens, base_lens / max(scale, 1.0))

        self.camera = camera
        self._root = np.asarray(first_root, dtype=float)

    def update(self, new_root):
        delta_root = np.asarray(new_root, dtype=float) - self._root
        self.camera.location.x += float(delta_root[0])
        self.camera.location.y += float(delta_root[1])
        self._root = np.asarray(new_root, dtype=float)


class MeshesData:
    def __init__(self, vertices, faces, mode, color="Oranges", always_on_floor=False):
        data = vertices.copy()[..., [2, 0, 1]]
        data[..., 2] -= data[..., 2].min()
        if always_on_floor:
            data[..., 2] -= data[..., 2].min(1)[:, None]
        self.data = data
        self.faces = faces
        self.mode = mode
        self.color = color
        self.N = len(data)
        self.trajectory = data[:, :, [0, 1]].mean(1)
        self.mat = body_material(*resolve_single_color(color))

    def get_sequence_mat(self, frac):
        color_a, color_b = resolve_palette(self.color)
        return body_material(*lerp_color(color_a, color_b, frac))

    def get_root(self, index):
        return self.data[index].mean(0)

    def get_mean_root(self):
        return self.data.mean((0, 1))

    def get_body_extent(self, index=0):
        return get_extent(self.data[index])

    def get_scene_extent(self):
        return self.data.max(axis=(0, 1)) - self.data.min(axis=(0, 1))

    def load_in_blender(self, index, material):
        name = f"{index:04d}"
        load_numpy_vertices_into_blender(self.data[index], self.faces, name, material)
        return [name]

    def __len__(self):
        return self.N


def resolve_chain_roles(spec: SkeletonSpec):
    if spec.name == "humanml3d":
        return ["left_leg", "right_leg", "torso", "left_arm", "right_arm"]
    if spec.name == "snapmogen":
        return ["torso", "left_arm", "right_arm", "left_leg", "right_leg"]
    return ["torso"] * len(spec.kinematic_tree)


def resolve_sequence_chain_colors(spec: SkeletonSpec, frac: float):
    mix = min(1.0, 0.42 + 0.72 * frac)
    colors = []
    for role in resolve_chain_roles(spec):
        base_color = JOINT_ROLE_COLORS[role]
        colors.append(lerp_color(SEQUENCE_FADE_COLOR, base_color, mix))
    return colors


def resolve_static_chain_colors(spec: SkeletonSpec):
    return [JOINT_ROLE_COLORS[role] for role in resolve_chain_roles(spec)]


def canonicalize_joints(joints: np.ndarray, spec: SkeletonSpec) -> np.ndarray:
    poses = joints.copy()
    translation = joints[:, spec.root_idx, :].copy()
    translation[:, 1] = 0
    trajectory = translation[:, [0, 2]]

    feet = poses[:, spec.floor_joint_indices, 1]
    floor_height = np.min(feet, axis=1, keepdims=True)
    poses[:, :, 1] -= floor_height
    poses[:, :, [0, 2]] -= trajectory[:, None, :]
    trajectory = trajectory - trajectory[:1]

    across = (
        poses[:, spec.right_hip_idx, :]
        - poses[:, spec.left_hip_idx, :]
        + poses[:, spec.right_shoulder_idx, :]
        - poses[:, spec.left_shoulder_idx, :]
    )
    forward = np.stack((-across[:, 2], across[:, 0]), axis=-1)
    forward = forward / np.linalg.norm(forward, axis=-1, keepdims=True).clip(min=1e-8)

    sin = forward[:, 0]
    cos = forward[:, 1]
    rotation = np.stack(
        (
            np.stack((cos, sin), axis=-1),
            np.stack((-sin, cos), axis=-1),
        ),
        axis=-2,
    )
    trajectory_rotated = np.einsum("ij,ijk->ik", trajectory, rotation)
    poses_rotated = np.einsum("ilj,ijk->ilk", poses[:, :, [0, 2]], rotation)
    poses_rotated = np.stack(
        (poses_rotated[:, :, 0], poses[:, :, 1], poses_rotated[:, :, 1]),
        axis=-1,
    )
    poses_rotated[:, :, (0, 2)] += trajectory_rotated[:, None, :]
    return poses_rotated


class JointsData:
    def __init__(
        self,
        joints,
        spec: SkeletonSpec,
        mode,
        canonicalize=False,
        always_on_floor=False,
        color="Oranges",
    ):
        data = np.asarray(joints, dtype=np.float32).copy()
        if data.ndim != 3 or data.shape[1:] != (len(spec.joint_names), 3):
            raise ValueError(f"Expected {spec.name} joints shaped [T, {len(spec.joint_names)}, 3], got {data.shape}.")
        if len(data) == 0 or not np.isfinite(data).all():
            raise ValueError("Joint positions must be nonempty and finite.")
        if canonicalize:
            data = canonicalize_joints(data, spec)
        data = data[..., [2, 0, 1]]
        data *= spec.render_scale
        data -= data[[0], [spec.root_idx], :]
        data[..., 2] -= data[..., 2].min()
        if always_on_floor:
            data[..., 2] -= data[..., 2].min(1)[:, None]

        self.data = data
        self.spec = spec
        self.mode = mode
        self.color = color
        self.N = len(data)
        self.trajectory = data[:, spec.root_idx, [0, 1]]
        self.chain_roles = resolve_chain_roles(spec)
        self.chain_colors = resolve_static_chain_colors(spec)
        self.root_color = JOINT_ROLE_COLORS["torso"]
        self.mats = [joint_material(*color_rgba) for color_rgba in self.chain_colors]
        self.root_mat = joint_material(*self.root_color)

    def get_sequence_mat(self, frac):
        chain_colors = resolve_sequence_chain_colors(self.spec, frac)
        return {
            "root": joint_material(*lerp_color(SEQUENCE_FADE_COLOR, JOINT_ROLE_COLORS["torso"], min(1.0, 0.42 + 0.64 * frac))),
            "chains": [joint_material(*color_rgba) for color_rgba in chain_colors],
        }

    @property
    def mat(self):
        return {"root": self.root_mat, "chains": self.mats}

    def get_root(self, index):
        return self.data[index, self.spec.root_idx]

    def get_mean_root(self):
        return self.data[:, self.spec.root_idx].mean(0)

    def get_body_extent(self, index=0):
        return get_extent(self.data[index])

    def get_scene_extent(self):
        return self.data.max(axis=(0, 1)) - self.data.min(axis=(0, 1))

    def chain_joint_radius(self, role: str) -> float:
        del role
        return 0.048

    def load_in_blender(self, index, mats):
        skeleton = self.data[index]
        root = skeleton[self.spec.root_idx]
        root_radius = self.chain_joint_radius("torso")
        drawn_joints = {self.spec.root_idx}
        sphere(root_radius, root, mats["root"])

        for chain_index, chain in enumerate(self.spec.kinematic_tree):
            role = self.chain_roles[min(chain_index, len(self.chain_roles) - 1)]
            joint_radius = self.chain_joint_radius(role)
            material = mats["chains"][min(chain_index, len(mats["chains"]) - 1)]
            for joint_a, joint_b in zip(chain[:-1], chain[1:]):
                cylinder_between_only(
                    skeleton[joint_a],
                    skeleton[joint_b],
                    joint_radius * 0.68,
                    material,
                )
                if joint_a not in drawn_joints:
                    sphere(joint_radius, skeleton[joint_a], material)
                    drawn_joints.add(joint_a)
                if joint_b not in drawn_joints:
                    sphere(joint_radius, skeleton[joint_b], material)
                    drawn_joints.add(joint_b)
        return ["Cylinder", "Sphere"]

    def __len__(self):
        return self.N


def sphere(radius, location, material):
    bpy.ops.mesh.primitive_uv_sphere_add(
        segments=50,
        ring_count=50,
        radius=radius,
        location=location,
    )
    bpy.context.object.active_material = material


def cylinder_between_only(point_a, point_b, radius, material):
    x1, y1, z1 = point_a
    x2, y2, z2 = point_b
    dx = x2 - x1
    dy = y2 - y1
    dz = z2 - z1
    dist = math.sqrt(dx**2 + dy**2 + dz**2)
    if dist < 1e-8:
        return

    phi = math.atan2(dy, dx)
    theta = math.acos(max(min(dz / dist, 1.0), -1.0))

    bpy.ops.mesh.primitive_cylinder_add(
        radius=radius,
        depth=max(dist - 0.2 * radius, 1e-5),
        location=(dx / 2 + x1, dy / 2 + y1, dz / 2 + z1),
        enter_editmode=True,
    )
    bpy.ops.mesh.select_mode(type="EDGE")
    bpy.ops.mesh.select_all(action="DESELECT")
    bpy.ops.mesh.select_face_by_sides(number=32, extend=False)
    bpy.ops.mesh.bevel(offset=radius, segments=8)
    bpy.ops.object.editmode_toggle(False)
    bpy.context.object.rotation_euler[1] = theta
    bpy.context.object.rotation_euler[2] = phi
    bpy.context.object.active_material = material


def frame_indices(mode: str, nframes: int, vis_frame_num: int, downsample: int):
    if mode == "sequence":
        return list(np.round(np.linspace(0, nframes - 1, min(vis_frame_num, nframes))).astype(int))
    if mode == "frame":
        return [index for index in range(nframes) if index % max(downsample, 1) == 0]
    if mode == "video":
        return list(range(nframes))
    raise ValueError(f"Unsupported render mode: {mode}")


def encode_video_from_frames(frames_dir: Path, output_path: Path, fps: int):
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-framerate",
        str(fps),
        "-i",
        str(frames_dir / "frame_%04d.png"),
        "-pix_fmt",
        "yuv420p",
        str(output_path),
    ]
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("MP4 export requires FFmpeg on PATH; PNG modes do not require it.")
    try:
        subprocess.run(command, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"FFmpeg could not create {output_path}: {exc.stderr[-2000:]}") from exc


def render_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    output_path: Path,
    mode: str,
    vis_frame_num: int = 8,
    downsample: int = 8,
    fps: int = 20,
    color: str = "Oranges",
    always_on_floor: bool = False,
    disable_floor: bool = False,
    res: str = "med",
    samples: int = 64,
    accelerator: str = "gpu",
    device_ids=(0,),
    camera_lens: float | None = None,
    camera_distance_scale: float = 1.0,
    camera_height_offset: float = 0.0,
    transparent_bg: bool = False,
):
    ensure_scene(res=res, accelerator=accelerator, device_ids=device_ids, transparent_bg=transparent_bg, samples=samples)
    delete_matching_objects(["SmallPlane", "BigPlane", "Cylinder", "Sphere"])

    data = MeshesData(
        vertices,
        faces,
        mode=mode,
        color=color,
        always_on_floor=always_on_floor,
    )
    if not disable_floor:
        plot_floor(data.data, big_plane=False)
    camera = Camera(
        first_root=data.get_root(0),
        mode=mode,
        is_mesh=True,
        body_extent=data.get_body_extent(0),
        scene_extent=data.get_scene_extent(),
        camera_lens=camera_lens,
        camera_distance_scale=camera_distance_scale,
        camera_height_offset=camera_height_offset,
    )
    indices = frame_indices(mode, len(data), vis_frame_num, downsample)

    if mode == "sequence":
        camera.update(data.get_mean_root())
        imported = []
        for render_index, frame_index in enumerate(indices):
            frac = render_index / max(len(indices) - 1, 1)
            imported.extend(data.load_in_blender(frame_index, data.get_sequence_mat(frac)))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        render_current_frame(output_path)
        delete_matching_objects(imported)
    elif mode == "frame":
        output_path.mkdir(parents=True, exist_ok=True)
        for frame_index in indices:
            camera.update(data.get_root(frame_index))
            imported = data.load_in_blender(frame_index, data.mat)
            render_current_frame(output_path / f"frame_{frame_index:04d}.png")
            delete_matching_objects(imported)
    else:
        frames_dir = output_path.parent / f"{output_path.stem}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for frame_index in indices:
            camera.update(data.get_root(frame_index))
            imported = data.load_in_blender(frame_index, data.mat)
            render_current_frame(frames_dir / f"frame_{frame_index:04d}.png")
            delete_matching_objects(imported)
        encode_video_from_frames(frames_dir, output_path, fps=fps)
        shutil.rmtree(frames_dir)

    delete_matching_objects(["SmallPlane", "BigPlane", "Cylinder", "Sphere"])


def render_joints(
    joints: np.ndarray,
    spec: SkeletonSpec,
    output_path: Path,
    mode: str,
    vis_frame_num: int = 8,
    downsample: int = 8,
    fps: int = 20,
    color: str = "Oranges",
    canonicalize: bool = False,
    always_on_floor: bool = False,
    disable_floor: bool = False,
    res: str = "med",
    samples: int = 64,
    accelerator: str = "gpu",
    device_ids=(0,),
    camera_lens: float | None = None,
    camera_distance_scale: float = 1.0,
    camera_height_offset: float = 0.0,
    transparent_bg: bool = False,
):
    ensure_scene(res=res, accelerator=accelerator, device_ids=device_ids, transparent_bg=transparent_bg, samples=samples)
    delete_matching_objects(["SmallPlane", "BigPlane", "Cylinder", "Sphere"])

    data = JointsData(
        joints,
        spec=spec,
        mode=mode,
        color=color,
        canonicalize=canonicalize,
        always_on_floor=always_on_floor,
    )
    if not disable_floor:
        plot_floor(data.data, big_plane=False)
    camera = Camera(
        first_root=data.get_root(0),
        mode=mode,
        is_mesh=False,
        body_extent=data.get_body_extent(0),
        scene_extent=data.get_scene_extent(),
        camera_lens=camera_lens,
        camera_distance_scale=camera_distance_scale,
        camera_height_offset=camera_height_offset,
    )
    indices = frame_indices(mode, len(data), vis_frame_num, downsample)

    if mode == "sequence":
        camera.update(data.get_mean_root())
        imported = []
        for render_index, frame_index in enumerate(indices):
            frac = render_index / max(len(indices) - 1, 1)
            imported.extend(data.load_in_blender(frame_index, data.get_sequence_mat(frac)))
        output_path.parent.mkdir(parents=True, exist_ok=True)
        render_current_frame(output_path)
        delete_matching_objects(imported)
    elif mode == "frame":
        output_path.mkdir(parents=True, exist_ok=True)
        for frame_index in indices:
            camera.update(data.get_root(frame_index))
            imported = data.load_in_blender(frame_index, data.mat)
            render_current_frame(output_path / f"frame_{frame_index:04d}.png")
            delete_matching_objects(imported)
    else:
        frames_dir = output_path.parent / f"{output_path.stem}_frames"
        frames_dir.mkdir(parents=True, exist_ok=True)
        for frame_index in indices:
            camera.update(data.get_root(frame_index))
            imported = data.load_in_blender(frame_index, data.mat)
            render_current_frame(frames_dir / f"frame_{frame_index:04d}.png")
            delete_matching_objects(imported)
        encode_video_from_frames(frames_dir, output_path, fps=fps)
        shutil.rmtree(frames_dir)

    delete_matching_objects(["SmallPlane", "BigPlane", "Cylinder", "Sphere"])
