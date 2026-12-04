from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import replace
import os
from pathlib import Path

import numpy as np

from motionrender.skeletons import SNAPMOGEN_SMPL_MAPPING_VERSION, get_skeleton_spec, infer_dataset


def parse_args():
    parser = argparse.ArgumentParser(
        description="Render HumanML3D and SnapMoGen joint arrays as SMPL meshes or ball-stick skeletons."
    )
    parser.add_argument("--npy", nargs="+", help="Exact joint npy file(s) to render.")
    parser.add_argument("--input-dir", help="Directory to scan recursively for joint npy files.")
    parser.add_argument("--file_dir", help="light-t2m compatible alias for --input-dir.")
    parser.add_argument("--motion_list", nargs="+", help="light-t2m compatible motion stem list without .npy.")
    parser.add_argument("--glob", default="*.npy", help="Glob used with --input-dir or --file_dir.")

    parser.add_argument(
        "--dataset",
        default="auto",
        choices=["auto", "humanml3d", "snapmogen"],
        help="Dataset type. Use auto to infer from joint count.",
    )
    parser.add_argument(
        "--render-style",
        default="ball-stick",
        choices=["smpl", "ball-stick"],
        help="Render as fitted SMPL mesh or ball-stick skeleton.",
    )
    parser.add_argument(
        "--mode",
        default="video",
        choices=["video", "sequence", "frame"],
        help="Output video, a single sequence image, or multiple frame pngs.",
    )

    parser.add_argument("--output-root", help="Optional root directory for rendered outputs.")
    parser.add_argument("--frame_dir", help="light-t2m compatible frame output directory.")
    parser.add_argument("--video_dir", help="light-t2m compatible video output directory.")
    parser.add_argument("--sequence_dir", help="light-t2m compatible sequence output directory.")
    parser.add_argument("--mesh_dir", help="light-t2m compatible SMPL cache directory.")

    parser.add_argument(
        "--render-deps",
        default=os.environ.get("MOTIONRENDER_ASSETS", str(Path(__file__).resolve().parent / "assets")),
        help="Directory containing SMPL render dependencies.",
    )
    parser.add_argument("--device", default="cuda:0", help="Torch device used for SMPL fitting.")
    parser.add_argument("--accelerator", default="gpu", choices=["gpu", "cpu"])
    parser.add_argument("--gpu-id", nargs="+", type=int, default=[0], help="Blender GPU id(s).")
    parser.add_argument("--scale", type=float, help="Multiply input coordinates by this value to obtain meters. Overrides the dataset scale.")
    parser.add_argument("--fps", type=int, help="Output FPS. Defaults to the dataset FPS when omitted.")
    parser.add_argument("--vis-frame-num", type=int, default=8)
    parser.add_argument("--downsample", type=int, default=8)
    parser.add_argument("--down_sample", dest="downsample", type=int, help="light-t2m compatible alias for --downsample.")
    parser.add_argument("--num-smplify-iters", type=int, default=150)
    parser.add_argument("--sigma", type=float, default=0.0, help="Temporal smoothing before SMPL fitting.")
    parser.add_argument("--res", default="ultra", choices=["low", "med", "high", "ultra"])
    parser.add_argument("--image_quality", choices=["low", "med", "high", "ultra"], help="light-t2m compatible alias for --res.")
    parser.add_argument("--samples", type=int, default=64, help="Cycles samples per pixel.")
    parser.add_argument("--color", default="Blues", help="SMPL material palette, e.g. Blues or Oranges. Ball-stick uses anatomical colors.")
    parser.add_argument("--canonicalize", action="store_true", help="Canonicalize joints before ball-stick rendering.")
    parser.add_argument("--always-on-floor", action="store_true")
    parser.add_argument("--on_floor", dest="always_on_floor", action="store_true", help="light-t2m compatible alias for --always-on-floor.")
    parser.add_argument("--disable_floor", action="store_true")
    parser.add_argument("--camera-lens", type=float)
    parser.add_argument("--camera-distance-scale", type=float, help="Optional camera distance multiplier. Defaults to 1.0 when omitted.")
    parser.add_argument("--camera-height-offset", type=float, default=0.0)
    parser.add_argument("--transparent-background", action="store_true", help="Transparent PNG backgrounds (frame and sequence modes only).")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    if args.image_quality:
        args.res = args.image_quality
    if args.file_dir and not args.input_dir:
        args.input_dir = args.file_dir
    if not args.npy and not args.input_dir:
        parser.error("Provide either --npy, --input-dir, or --file_dir.")
    for name in ("fps", "vis_frame_num", "downsample", "num_smplify_iters", "samples"):
        value = getattr(args, name)
        if value is not None and value <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if args.scale is not None and (not np.isfinite(args.scale) or args.scale <= 0):
        parser.error("--scale must be a finite positive number.")
    if not np.isfinite(args.sigma) or args.sigma < 0:
        parser.error("--sigma must be finite and nonnegative.")
    if any(index < 0 for index in args.gpu_id):
        parser.error("--gpu-id values must be nonnegative.")
    if args.npy and args.input_dir:
        parser.error("Choose --npy or --input-dir, rather than both.")
    if args.transparent_background and args.mode == "video":
        parser.error("Transparent backgrounds are supported for PNG output only.")
    return args


def normalize_device(device: str) -> str:
    if device == "cpu" or ":" in device:
        return device
    if device.isdigit():
        return f"cuda:{device}"
    return device


def collect_inputs(args) -> list[Path]:
    if args.npy:
        return [Path(path).expanduser().resolve() for path in args.npy]

    input_dir = Path(args.input_dir).expanduser().resolve()
    if args.motion_list:
        paths = []
        for stem in args.motion_list:
            candidate = input_dir / f"{stem}.npy"
            if candidate.is_file():
                paths.append(candidate.resolve())
                continue
            matches = sorted(input_dir.rglob(f"{stem}.npy"))
            if not matches:
                raise FileNotFoundError(f"Could not find {stem}.npy under {input_dir}")
            if len(matches) > 1:
                raise ValueError(f"Ambiguous motion stem {stem!r}: {len(matches)} matches; use --npy with exact paths.")
            paths.append(matches[0].resolve())
        return paths

    excluded_roots = [Path(value).expanduser().resolve() for value in
                      (args.output_root, args.mesh_dir, args.frame_dir, args.video_dir, args.sequence_dir) if value]
    return sorted(path.resolve() for path in input_dir.rglob(args.glob)
                  if path.is_file() and "rendered" not in path.relative_to(input_dir).parts
                  and not any(path.resolve().is_relative_to(folder) for folder in excluded_roots))


def resolve_render_fps(spec, explicit_fps: int | None) -> int:
    return explicit_fps if explicit_fps is not None else spec.default_fps


def resolve_camera_distance_scale(dataset: str, render_style: str, explicit_scale: float | None) -> float:
    del dataset, render_style
    if explicit_scale is not None:
        return explicit_scale
    return 1.0


def find_run_dir(path: Path) -> Path | None:
    for parent in [path.parent, *path.parents]:
        if (parent / "manifest.jsonl").is_file():
            return parent
    return None


def relative_source_path(path: Path, run_dir: Path | None, input_dir: str | None) -> Path:
    if input_dir:
        try:
            return path.relative_to(Path(input_dir).expanduser().resolve())
        except ValueError:
            pass
    if run_dir:
        try:
            return path.relative_to(run_dir)
        except ValueError:
            pass
    return Path(path.name)


def build_output_path(path: Path, run_dir: Path | None, args) -> tuple[Path, Path]:
    stem = path.stem
    if args.mode == "frame" and args.frame_dir:
        output_path = Path(args.frame_dir).expanduser().resolve() / stem
    elif args.mode == "video" and args.video_dir:
        output_path = Path(args.video_dir).expanduser().resolve() / f"{stem}.mp4"
    elif args.mode == "sequence" and args.sequence_dir:
        output_path = Path(args.sequence_dir).expanduser().resolve() / f"{stem}.png"
    else:
        relative = relative_source_path(path, run_dir, args.input_dir).with_suffix("")
        base_root = (
            Path(args.output_root).expanduser().resolve()
            if args.output_root
            else (run_dir / "rendered" if run_dir else path.parent / "rendered")
        )
        style_root = base_root / args.render_style / args.mode
        if args.mode == "video":
            output_path = style_root / relative.parent / f"{relative.name}.mp4"
        elif args.mode == "sequence":
            output_path = style_root / relative.parent / f"{relative.name}.png"
        else:
            output_path = style_root / relative

    if args.mesh_dir:
        cache_path = Path(args.mesh_dir).expanduser().resolve() / f"{stem}.npy"
    else:
        relative = relative_source_path(path, run_dir, args.input_dir).with_suffix(".npy")
        base_root = (
            Path(args.output_root).expanduser().resolve()
            if args.output_root
            else (run_dir / "rendered" if run_dir else path.parent / "rendered")
        )
        cache_path = base_root / "cache" / "smpl_vertices" / relative
    return output_path, cache_path


def should_skip(output_path: Path, mode: str, overwrite: bool) -> bool:
    if overwrite:
        return False
    if mode == "frame":
        return output_path.is_dir() and any(output_path.glob("*.png"))
    return output_path.exists()


def main():
    args = parse_args()
    args.device = normalize_device(args.device)

    from motionrender.blender_backend import render_joints, render_mesh

    render_deps_root = Path(args.render_deps).expanduser().resolve()
    smpl_faces_path = render_deps_root / "smpl" / "smplfaces.npy"
    if args.render_style == "smpl" and not smpl_faces_path.is_file():
        raise FileNotFoundError(f"Could not find SMPL faces file at {smpl_faces_path}")

    if args.render_style == "smpl":
        import torch
        from motionrender.smpl_fit.fit import fit_motion_to_vertices
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable for SMPL fitting; use --device cpu.")
    faces = np.load(smpl_faces_path) if args.render_style == "smpl" else None

    npy_paths = collect_inputs(args)
    if not npy_paths:
        raise FileNotFoundError("No npy files matched the given inputs.")

    if args.npy and len(npy_paths) > 1 and not args.input_dir:
        args.input_dir = os.path.commonpath([str(path.parent) for path in npy_paths])
    rendered = 0
    for npy_path in npy_paths:
        array = np.load(npy_path, allow_pickle=False)
        if array.ndim != 3 or array.shape[-1] != 3:
            print(f"[skip] {npy_path} is not a joint array shaped [T, J, 3]: {array.shape}")
            continue

        dataset = args.dataset if args.dataset != "auto" else infer_dataset(npy_path, array)
        spec = get_skeleton_spec(dataset)
        if args.scale is not None:
            spec = replace(spec, render_scale=args.scale)
        if array.shape[1] != len(spec.joint_names):
            raise ValueError(f"{npy_path}: {dataset} expects {len(spec.joint_names)} joints, got {array.shape[1]}.")
        if len(array) == 0 or not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all():
            raise ValueError(f"{npy_path}: expected a nonempty finite numeric motion array.")
        array = array.astype(np.float32, copy=False)
        fps = resolve_render_fps(spec, args.fps)
        camera_distance_scale = resolve_camera_distance_scale(dataset, args.render_style, args.camera_distance_scale)
        run_dir = find_run_dir(npy_path)
        output_path, cache_path = build_output_path(npy_path, run_dir, args)

        if should_skip(output_path, args.mode, args.overwrite):
            print(f"[skip] {output_path} already exists")
            continue

        print(f"[render] dataset={dataset} style={args.render_style} mode={args.mode}")
        print(f"         input : {npy_path}")
        print(f"         output: {output_path}")

        if args.render_style == "smpl":
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_metadata_path = cache_path.with_suffix(".json")
            cache_metadata = {
                "source_sha256": hashlib.sha256(npy_path.read_bytes()).hexdigest(),
                "dataset": dataset, "scale": spec.render_scale,
                "sigma": args.sigma, "num_smplify_iters": args.num_smplify_iters,
                "assets_dir": str(render_deps_root),
            }
            if dataset == "snapmogen":
                cache_metadata["joint_mapping"] = SNAPMOGEN_SMPL_MAPPING_VERSION
            cached_metadata = None
            if cache_metadata_path.is_file():
                try:
                    cached_metadata = json.loads(cache_metadata_path.read_text())
                except (OSError, ValueError):
                    pass
            if cache_path.is_file() and cached_metadata == cache_metadata and not args.overwrite:
                vertices = np.load(cache_path, allow_pickle=False)
            else:
                vertices = fit_motion_to_vertices(
                    array,
                    dataset=dataset,
                    device=device,
                    num_smplify_iters=args.num_smplify_iters,
                    sigma=args.sigma,
                    scale=spec.render_scale,
                    assets_dir=render_deps_root,
                )

            np.save(cache_path, vertices)
            cache_metadata_path.write_text(json.dumps(cache_metadata, indent=2) + "\n")
            render_mesh(
                vertices=vertices,
                faces=faces,
                output_path=output_path,
                mode=args.mode,
                vis_frame_num=args.vis_frame_num,
                downsample=args.downsample,
                fps=fps,
                color=args.color,
                always_on_floor=args.always_on_floor,
                disable_floor=args.disable_floor,
                res=args.res,
                samples=args.samples,
                transparent_bg=args.transparent_background,
                accelerator=args.accelerator,
                device_ids=tuple(args.gpu_id),
                camera_lens=args.camera_lens,
                camera_distance_scale=camera_distance_scale,
                camera_height_offset=args.camera_height_offset,
            )
        else:
            render_joints(
                joints=array,
                spec=spec,
                output_path=output_path,
                mode=args.mode,
                vis_frame_num=args.vis_frame_num,
                downsample=args.downsample,
                fps=fps,
                color=args.color,
                canonicalize=args.canonicalize,
                always_on_floor=args.always_on_floor,
                disable_floor=args.disable_floor,
                res=args.res,
                samples=args.samples,
                transparent_bg=args.transparent_background,
                accelerator=args.accelerator,
                device_ids=tuple(args.gpu_id),
                camera_lens=args.camera_lens,
                camera_distance_scale=camera_distance_scale,
                camera_height_offset=args.camera_height_offset,
            )
        rendered += 1

    if not rendered:
        print("No files rendered; inputs may have been skipped or outputs already exist.")
    else:
        print(f"Rendered {rendered} file(s).")


if __name__ == "__main__":
    main()

