#!/usr/bin/env python3
"""
Step C — nuScenes Dataset Loader for Alpamayo-R1
==================================================
Provides a PyTorch Dataset that loads nuScenes samples in the exact format
expected by the Alpamayo-R1 model (matching load_physical_aiavdataset.py output).

Requirements:
    pip install nuscenes-devkit torch Pillow scipy

Usage:
    from step_c_nuscenes_dataset import NuScenesAlpamayoDataset

    dataset = NuScenesAlpamayoDataset(
        nuscenes_root="/path/to/nuscenes",
        index_path="nuscenes_sample_index.json",
        split="train",
    )
    sample = dataset[0]
"""

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import scipy.spatial.transform as spt
import torch
from PIL import Image
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

# ═══════════════════════════════════════════════════════════════════════
#  Camera mapping: nuScenes → Alpamayo-R1 Physical AI AV indices
# ═══════════════════════════════════════════════════════════════════════

NUSCENES_CAMERA_MAP = {
    "CAM_FRONT_LEFT": {"alpamayo_index": 0, "role": "cross_left_120fov"},
    "CAM_FRONT": {"alpamayo_index": 1, "role": "front_wide_120fov"},
    "CAM_FRONT_RIGHT": {"alpamayo_index": 2, "role": "cross_right_120fov"},
}
TELE_CAMERA_INDEX = 6  # Simulated telephoto via center-crop of CAM_FRONT
TELE_CROP_RATIO = 0.43  # Approximate 30°/70° FOV ratio



def _center_crop_for_tele(img: np.ndarray, crop_ratio: float = TELE_CROP_RATIO) -> np.ndarray:
    """Center-crop an image to simulate a telephoto camera.

    Args:
        img: (H, W, 3) uint8 image
        crop_ratio: fraction of each dimension to keep

    Returns:
        Cropped image resized back to original dimensions.
    """
    h, w = img.shape[:2]
    ch, cw = int(h * crop_ratio), int(w * crop_ratio)
    y0 = (h - ch) // 2
    x0 = (w - cw) // 2
    cropped = img[y0 : y0 + ch, x0 : x0 + cw]
    # Resize back to original resolution so all cameras have same shape
    from PIL import Image as _Img

    cropped_pil = _Img.fromarray(cropped)
    resized = cropped_pil.resize((w, h), _Img.BILINEAR)
    return np.array(resized)


# ═══════════════════════════════════════════════════════════════════════
#  Ego pose interpolation utilities
# ═══════════════════════════════════════════════════════════════════════


def _get_ego_poses_for_scene(nusc, scene_token: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collect all ego poses in a scene from lidar sample_data (highest frequency ~20Hz).

    Returns:
        timestamps: (N,) int64 microseconds
        translations: (N, 3) float64
        quaternions: (N, 4) float64 (x,y,z,w format from nuScenes)
    """
    scene = nusc.get("scene", scene_token)
    first_sample = nusc.get("sample", scene["first_sample_token"])

    # Use LIDAR_TOP for highest frequency ego poses
    lidar_token = first_sample["data"]["LIDAR_TOP"]
    timestamps = []
    translations = []
    quaternions = []

    sd = nusc.get("sample_data", lidar_token)
    # Walk backward to the very first sample_data
    while sd["prev"]:
        sd = nusc.get("sample_data", sd["prev"])

    # Walk forward collecting all ego poses
    while True:
        ego = nusc.get("ego_pose", sd["ego_pose_token"])
        timestamps.append(sd["timestamp"])
        translations.append(ego["translation"])
        quaternions.append(ego["rotation"])  # w,x,y,z in nuScenes
        if not sd["next"]:
            break
        sd = nusc.get("sample_data", sd["next"])

    timestamps = np.array(timestamps, dtype=np.int64)
    translations = np.array(translations, dtype=np.float64)
    # nuScenes quaternions are (w,x,y,z), scipy expects (x,y,z,w)
    quats = np.array(quaternions, dtype=np.float64)
    quats_scipy = np.roll(quats, -1, axis=1)  # (w,x,y,z) → (x,y,z,w)

    sort_idx = np.argsort(timestamps)
    return timestamps[sort_idx], translations[sort_idx], quats_scipy[sort_idx]


def _interpolate_ego_poses(
    ref_timestamps_us: np.ndarray,
    all_timestamps_us: np.ndarray,
    all_translations: np.ndarray,
    all_quaternions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate ego poses to specified timestamps.

    Args:
        ref_timestamps_us: target timestamps (microseconds)
        all_timestamps_us: source timestamps from ego poses
        all_translations: (N, 3) source translations
        all_quaternions: (N, 4) source quaternions (scipy x,y,z,w)

    Returns:
        interp_xyz: (T, 3) interpolated positions
        interp_quat: (T, 4) interpolated quaternions (scipy format)
    """
    ref_sec = ref_timestamps_us.astype(np.float64) / 1e6
    src_sec = all_timestamps_us.astype(np.float64) / 1e6

    # Linear interpolation for translation
    interp_xyz = np.zeros((len(ref_sec), 3), dtype=np.float64)
    for dim in range(3):
        interp_xyz[:, dim] = np.interp(ref_sec, src_sec, all_translations[:, dim])

    # Slerp for rotation
    rotations = spt.Rotation.from_quat(all_quaternions)
    slerp = spt.Slerp(src_sec, rotations)

    # Clamp query times to source range
    ref_sec_clamped = np.clip(ref_sec, src_sec[0], src_sec[-1])
    interp_rot = slerp(ref_sec_clamped)
    interp_quat = interp_rot.as_quat()  # (T, 4) scipy format

    return interp_xyz, interp_quat


# ═══════════════════════════════════════════════════════════════════════
#  Dataset class
# ═══════════════════════════════════════════════════════════════════════


class NuScenesAlpamayoDataset(Dataset):
    """PyTorch Dataset that loads nuScenes data in Alpamayo-R1 format.

    Each __getitem__ returns a dict compatible with the model's inference pipeline.
    """

    def __init__(
        self,
        nuscenes_root: str,
        index_path: str,
        split: str = "train",
        version: str = "v1.0-trainval",
        num_history_steps: int = 16,
        num_future_steps: int = 64,
        time_step: float = 0.1,
        num_frames: int = 4,
        semantic_jsonl: str | None = None,
        cache_ego_poses: bool = True,
    ):
        """Initialize the dataset.

        Args:
            nuscenes_root: Path to nuScenes dataset root.
            index_path: Path to nuscenes_sample_index.json (from step_b1).
            split: "train", "val", or "test".
            version: nuScenes version string.
            num_history_steps: Number of ego history steps (16 = 1.6s @ 10Hz).
            num_future_steps: Number of ego future steps (64 = 6.4s @ 10Hz).
            time_step: Time step in seconds (0.1 = 10Hz).
            num_frames: Number of camera frames per camera (4 = t0-0.3s to t0).
            semantic_jsonl: Optional path to semantic slots JSONL (from step_b2).
            cache_ego_poses: Whether to cache ego poses per scene (recommended).
        """
        from nuscenes.nuscenes import NuScenes

        logger.info(f"Loading nuScenes {version} from {nuscenes_root}...")
        self.nusc = NuScenes(version=version, dataroot=nuscenes_root, verbose=False)
        self.nuscenes_root = Path(nuscenes_root)
        self.num_history_steps = num_history_steps
        self.num_future_steps = num_future_steps
        self.time_step = time_step
        self.num_frames = num_frames

        # Load alignment index
        logger.info(f"Loading index from {index_path}...")
        with open(index_path) as f:
            index_data = json.load(f)

        # Filter by split
        self.samples = []
        for token, info in index_data["samples"].items():
            if info.get("qa_split") == split or self._scene_in_split(
                info["scene_token"], split, index_data
            ):
                self.samples.append(
                    {
                        "sample_token": token,
                        "scene_token": info["scene_token"],
                        "timestamp": info["timestamp"],
                    }
                )

        # If semantic_jsonl provided, split might be from step_b2
        # Rebuild using step_b2 split assignment
        if semantic_jsonl and Path(semantic_jsonl).exists():
            self._load_semantic_slots(semantic_jsonl, split)

        logger.info(f"  {split}: {len(self.samples)} samples")

        # Ego pose cache: scene_token → (timestamps, translations, quaternions)
        self._ego_cache: dict[str, tuple] = {}
        self._cache_ego_poses = cache_ego_poses

        # Semantic slots lookup
        self.semantic_slots: dict[str, dict] = {}
        if semantic_jsonl and Path(semantic_jsonl).exists():
            self._load_semantic_slots_data(semantic_jsonl)

    def _scene_in_split(self, scene_token: str, split: str, index_data: dict) -> bool:
        """Check if a scene belongs to the requested split."""
        scene_info = index_data.get("scenes", {}).get(scene_token, {})
        return scene_info.get("qa_split") == split

    def _load_semantic_slots(self, jsonl_path: str, split: str):
        """Reload sample list from semantic JSONL which has its own split assignment."""
        tokens_in_split = set()
        with open(jsonl_path) as f:
            for line in f:
                record = json.loads(line.strip())
                if record.get("split") == split:
                    tokens_in_split.add(record["sample_token"])

        if tokens_in_split:
            self.samples = [s for s in self.samples if s["sample_token"] in tokens_in_split]

    def _load_semantic_slots_data(self, jsonl_path: str):
        """Load semantic slot data from JSONL."""
        with open(jsonl_path) as f:
            for line in f:
                record = json.loads(line.strip())
                self.semantic_slots[record["sample_token"]] = record.get("semantic_slots", {})

    def __len__(self) -> int:
        return len(self.samples)

    def _get_ego_poses(self, scene_token: str):
        """Get (or cache) ego poses for a scene."""
        if self._cache_ego_poses and scene_token in self._ego_cache:
            return self._ego_cache[scene_token]

        result = _get_ego_poses_for_scene(self.nusc, scene_token)

        if self._cache_ego_poses:
            self._ego_cache[scene_token] = result
        return result

    def _load_camera_images(
        self, sample: dict, t0_us: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Load and process camera images for a nuScenes sample.

        Returns:
            image_frames: (N_cameras=4, num_frames, 3, H, W) uint8
            camera_indices: (N_cameras=4,) int64
            relative_timestamps: (N_cameras, num_frames) float32
            absolute_timestamps: (N_cameras, num_frames) int64
        """
        nusc_sample = self.nusc.get("sample", sample["sample_token"])
        dt_us = int(self.time_step * 1e6)

        # Target image timestamps: [t0 - (num_frames-1)*dt, ..., t0]
        image_target_ts = np.array(
            [t0_us - (self.num_frames - 1 - i) * dt_us for i in range(self.num_frames)],
            dtype=np.int64,
        )

        all_frames = []
        all_cam_indices = []
        all_abs_timestamps = []

        cameras_to_load = [
            ("CAM_FRONT_LEFT", 0),
            ("CAM_FRONT", 1),
            ("CAM_FRONT_RIGHT", 2),
            ("CAM_FRONT", TELE_CAMERA_INDEX),  # center-crop for tele
        ]

        for cam_name, cam_idx in cameras_to_load:
            cam_token = nusc_sample["data"][cam_name]
            frames_for_cam = []
            timestamps_for_cam = []

            for target_ts in image_target_ts:
                # Find closest sample_data to target timestamp
                sd = self.nusc.get("sample_data", cam_token)
                best_sd = sd
                best_diff = abs(sd["timestamp"] - target_ts)

                # Search backward
                curr = sd
                while curr["prev"]:
                    curr = self.nusc.get("sample_data", curr["prev"])
                    diff = abs(curr["timestamp"] - target_ts)
                    if diff < best_diff:
                        best_diff = diff
                        best_sd = curr
                    elif diff > best_diff:
                        break

                # Search forward
                curr = sd
                while curr["next"]:
                    curr = self.nusc.get("sample_data", curr["next"])
                    diff = abs(curr["timestamp"] - target_ts)
                    if diff < best_diff:
                        best_diff = diff
                        best_sd = curr
                    elif diff > best_diff:
                        break

                img_path = self.nuscenes_root / best_sd["filename"]
                img = np.array(Image.open(img_path))  # (H, W, 3) uint8

                if cam_idx == TELE_CAMERA_INDEX:
                    img = _center_crop_for_tele(img)

                frames_for_cam.append(img)
                timestamps_for_cam.append(best_sd["timestamp"])

            # Stack frames: (num_frames, H, W, 3) → (num_frames, 3, H, W)
            frames_np = np.stack(frames_for_cam, axis=0)
            frames_tensor = torch.from_numpy(frames_np).permute(0, 3, 1, 2)  # (T, 3, H, W)

            all_frames.append(frames_tensor)
            all_cam_indices.append(cam_idx)
            all_abs_timestamps.append(torch.tensor(timestamps_for_cam, dtype=torch.int64))

        # Stack all cameras
        image_frames = torch.stack(all_frames, dim=0)  # (4, num_frames, 3, H, W)
        camera_indices = torch.tensor(all_cam_indices, dtype=torch.int64)
        abs_timestamps = torch.stack(all_abs_timestamps, dim=0)  # (4, num_frames)

        # Sort by camera index
        sort_order = torch.argsort(camera_indices)
        image_frames = image_frames[sort_order]
        camera_indices = camera_indices[sort_order]
        abs_timestamps = abs_timestamps[sort_order]

        # Relative timestamps in seconds
        t_min = abs_timestamps.min()
        relative_timestamps = (abs_timestamps - t_min).float() * 1e-6

        return image_frames, camera_indices, relative_timestamps, abs_timestamps

    def __getitem__(self, idx: int) -> dict[str, Any]:
        """Load a single sample.

        Returns a dict with keys matching the model's expected input format.
        """
        sample_info = self.samples[idx]
        sample_token = sample_info["sample_token"]
        scene_token = sample_info["scene_token"]
        t0_us = sample_info["timestamp"]
        dt_us = int(self.time_step * 1e6)

        # ── 1. Ego trajectory ──────────────────────────────────────────
        all_ts, all_xyz, all_quat = self._get_ego_poses(scene_token)

        # History timestamps: [t0 - (N-1)*dt, ..., t0]
        history_ts = np.array(
            [t0_us + int(i * dt_us) for i in range(-(self.num_history_steps - 1), 1)],
            dtype=np.int64,
        )
        # Future timestamps: [t0 + dt, ..., t0 + N*dt]
        future_ts = np.array(
            [t0_us + int((i + 1) * dt_us) for i in range(self.num_future_steps)],
            dtype=np.int64,
        )

        hist_xyz, hist_quat = _interpolate_ego_poses(history_ts, all_ts, all_xyz, all_quat)
        fut_xyz, fut_quat = _interpolate_ego_poses(future_ts, all_ts, all_xyz, all_quat)

        # Transform to local ego frame at t0
        t0_xyz = hist_xyz[-1].copy()
        t0_rot = spt.Rotation.from_quat(hist_quat[-1])
        t0_rot_inv = t0_rot.inv()

        hist_xyz_local = t0_rot_inv.apply(hist_xyz - t0_xyz).astype(np.float32)
        fut_xyz_local = t0_rot_inv.apply(fut_xyz - t0_xyz).astype(np.float32)
        hist_rot_local = (t0_rot_inv * spt.Rotation.from_quat(hist_quat)).as_matrix().astype(
            np.float32
        )
        fut_rot_local = (t0_rot_inv * spt.Rotation.from_quat(fut_quat)).as_matrix().astype(
            np.float32
        )

        # To torch with batch dims: (1, 1, T, ...)
        ego_history_xyz = torch.from_numpy(hist_xyz_local).unsqueeze(0).unsqueeze(0)
        ego_history_rot = torch.from_numpy(hist_rot_local).unsqueeze(0).unsqueeze(0)
        ego_future_xyz = torch.from_numpy(fut_xyz_local).unsqueeze(0).unsqueeze(0)
        ego_future_rot = torch.from_numpy(fut_rot_local).unsqueeze(0).unsqueeze(0)

        # ── 2. Camera images ──────────────────────────────────────────
        image_frames, camera_indices, rel_ts, abs_ts = self._load_camera_images(
            sample_info, t0_us
        )

        # ── 3. Semantic slots (optional) ──────────────────────────────
        semantic_slots = self.semantic_slots.get(sample_token, None)

        result = {
            "image_frames": image_frames,  # (4, num_frames, 3, H, W)
            "camera_indices": camera_indices,  # (4,)
            "ego_history_xyz": ego_history_xyz,  # (1, 1, 16, 3)
            "ego_history_rot": ego_history_rot,  # (1, 1, 16, 3, 3)
            "ego_future_xyz": ego_future_xyz,  # (1, 1, 64, 3)
            "ego_future_rot": ego_future_rot,  # (1, 1, 64, 3, 3)
            "relative_timestamps": rel_ts,  # (4, num_frames)
            "absolute_timestamps": abs_ts,  # (4, num_frames)
            "t0_us": t0_us,
            "sample_token": sample_token,
            "scene_token": scene_token,
        }

        if semantic_slots is not None:
            result["semantic_slots"] = semantic_slots

        return result


# ═══════════════════════════════════════════════════════════════════════
#  Collate function for DataLoader
# ═══════════════════════════════════════════════════════════════════════


def collate_fn(batch: list[dict]) -> dict[str, Any]:
    """Custom collate that handles variable-size images and metadata.

    For training, images are processed per-sample through the VLM processor,
    so we keep them as lists. Trajectories are stacked into batches.
    """
    result = {
        "image_frames": [s["image_frames"] for s in batch],
        "camera_indices": [s["camera_indices"] for s in batch],
        "relative_timestamps": [s.get("relative_timestamps") for s in batch],
        "ego_history_xyz": torch.cat([s["ego_history_xyz"] for s in batch], dim=0),
        "ego_history_rot": torch.cat([s["ego_history_rot"] for s in batch], dim=0),
        "ego_future_xyz": torch.cat([s["ego_future_xyz"] for s in batch], dim=0),
        "ego_future_rot": torch.cat([s["ego_future_rot"] for s in batch], dim=0),
        "t0_us": [s["t0_us"] for s in batch],
        "sample_token": [s["sample_token"] for s in batch],
    }

    if "semantic_slots" in batch[0] and batch[0]["semantic_slots"] is not None:
        result["semantic_slots"] = [s["semantic_slots"] for s in batch]

    return result


# ═══════════════════════════════════════════════════════════════════════
#  Semantic slot encoding for text prompt injection
# ═══════════════════════════════════════════════════════════════════════

SLOT_SHORT_NAMES = {
    "stop_required": "stop",
    "speed_intent": "speed",
    "yield_required": "yield",
    "focus_object_type": "obj",
    "focus_relation": "rel",
    "has_vru_risk": "vru",
}


def encode_semantic_slots_to_text(slots: dict) -> str:
    """Convert semantic slot dict to a compact text string for prompt injection.

    Example output: "stop=0 speed=keep yield=0 obj=car rel=front vru=0"
    """
    parts = []
    for group in ["rule", "interaction", "lane"]:
        group_slots = slots.get(group, {})
        for slot_name, value in group_slots.items():
            short = SLOT_SHORT_NAMES.get(slot_name)
            if short:
                parts.append(f"{short}={value}")
    return " ".join(parts)


def create_message_with_semantics(
    frames: torch.Tensor,
    semantic_text: str | None = None,
) -> list[dict]:
    """Construct chat message with optional semantic slot injection.

    Based on helper.create_message() but adds semantic information.
    """
    assert frames.ndim == 4, f"{frames.ndim=}, expected (N, C, H, W)"

    num_traj_token = 48
    hist_traj_placeholder = (
        f"<|traj_history_start|>{'<|traj_history|>' * num_traj_token}<|traj_history_end|>"
    )

    user_text = f"{hist_traj_placeholder}"

    if semantic_text:
        user_text += f" Context: {semantic_text}."

    user_text += " output the chain-of-thought reasoning of the driving process, then output the future trajectory."

    return [
        {
            "role": "system",
            "content": [
                {
                    "type": "text",
                    "text": "You are a driving assistant that generates safe and accurate actions.",
                }
            ],
        },
        {
            "role": "user",
            "content": [{"type": "image", "image": frame} for frame in frames]
            + [{"type": "text", "text": user_text}],
        },
        {
            "role": "assistant",
            "content": [{"type": "text", "text": "<|cot_start|>"}],
        },
    ]



# ═══════════════════════════════════════════════════════════════════════
#  Quick test
# ═══════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", required=True)
    parser.add_argument("--index", required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--num_samples", type=int, default=3)
    args = parser.parse_args()

    ds = NuScenesAlpamayoDataset(
        nuscenes_root=args.dataroot,
        index_path=args.index,
        split=args.split,
    )

    for i in range(min(args.num_samples, len(ds))):
        sample = ds[i]
        print(f"\nSample {i}: token={sample['sample_token']}")
        print(f"  image_frames: {sample['image_frames'].shape}")
        print(f"  camera_indices: {sample['camera_indices']}")
        print(f"  ego_history_xyz: {sample['ego_history_xyz'].shape}")
        print(f"  ego_future_xyz: {sample['ego_future_xyz'].shape}")
        print(f"  t0 position (should be ~0): {sample['ego_history_xyz'][0, 0, -1]}")