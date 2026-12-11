"""Standalone 500 Hz CPU MuJoCo closed-loop evaluator for split ONNX deployment.

Tests WML-3 System 0 (50 Hz ``decoder.onnx`` -> 500 Hz Unitree G1 PD servo)
coupled with asynchronous System 1 latent updates (``enc_motion.onnx`` at
50 / 10 / 5 Hz), 50 Hz latent slewing, cross-motion switching, and the
dual-stage disconnect watchdog (>200 ms ramp -> 1.0-1.5 s recovery to z_stand).

Usage:
  uv run src/supermimic/scripts/eval_mujoco_500hz.py \
    --ckpt-dir logs/SuperMimic-GenCoord-G1/<timestamp> \
    --motion-glob '~/HumanoidProjects/supermimic/motions/m1_mini5/*.npz' \
    --latent-hz 50 10 5 \
    --switch-test
"""

from __future__ import annotations

import argparse
import glob
import os
import time
from collections import deque
from dataclasses import dataclass

import mujoco
import numpy as np
import onnx
import onnxruntime as ort
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import get_g1_robot_cfg
from mjlab.entity.entity import Entity

NUM_GOAL_FRAMES = 10
GOAL_FRAME_STRIDE = 5
CONTROL_HZ = 50
CONTROL_DT = 1.0 / CONTROL_HZ
SIM_HZ = 500
SIM_DT = 1.0 / SIM_HZ
DECIMATION = SIM_HZ // CONTROL_HZ  # 10 substeps per 50 Hz policy step


def _parse_csv_floats(raw: str) -> np.ndarray:
  return np.array([float(x.strip()) for x in raw.split(",") if x.strip()], dtype=np.float32)


def _parse_csv_ints(raw: str) -> list[int]:
  return [int(round(float(x.strip()))) for x in raw.split(",") if x.strip()]


def _parse_csv_strs(raw: str) -> list[str]:
  return [x.strip() for x in raw.split(",") if x.strip()]


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
  """Hamilton product of wxyz quaternions (broadcastable over leading dims)."""
  w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
  w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
  return np.stack(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ],
    axis=-1,
  )


def _quat_conj(q: np.ndarray) -> np.ndarray:
  out = q.copy()
  out[..., 1:] = -out[..., 1:]
  return out


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
  """Convert unit wxyz quaternion (..., 4) to rotation matrix (..., 3, 3)."""
  w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
  xx, yy, zz = x * x, y * y, z * z
  xy, xz, yz = x * y, x * z, y * z
  wx, wy, wz = w * x, w * y, w * z
  r00 = 1.0 - 2.0 * (yy + zz)
  r01 = 2.0 * (xy - wz)
  r02 = 2.0 * (xz + wy)
  r10 = 2.0 * (xy + wz)
  r11 = 1.0 - 2.0 * (xx + zz)
  r12 = 2.0 * (yz - wx)
  r20 = 2.0 * (xz - wy)
  r21 = 2.0 * (yz + wx)
  r22 = 1.0 - 2.0 * (xx + yy)
  return np.stack(
    [
      np.stack([r00, r01, r02], axis=-1),
      np.stack([r10, r11, r12], axis=-1),
      np.stack([r20, r21, r22], axis=-1),
    ],
    axis=-2,
  )


def _quat_to_rot6d(q: np.ndarray) -> np.ndarray:
  """Match supermimic.utils.helpers.quat_to_rot6d (first two columns of R)."""
  mat = _quat_to_rotmat(q)
  return mat[..., :, :2].reshape(*q.shape[:-1], 6)


def _projected_gravity(root_quat_wxyz: np.ndarray) -> np.ndarray:
  """World gravity [0, 0, -1] expressed in root body frame: R^T @ [0, 0, -1]."""
  mat = _quat_to_rotmat(root_quat_wxyz)
  return -mat[2, :].astype(np.float32)


def _quat_to_yaw(q_wxyz: np.ndarray) -> float:
  w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
  return float(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _yaw_quat(yaw: float) -> np.ndarray:
  half = 0.5 * yaw
  return np.array([np.cos(half), 0.0, 0.0, np.sin(half)], dtype=np.float32)


def _pelvis_tilt_deg(q_wxyz: np.ndarray) -> float:
  x, y = float(q_wxyz[1]), float(q_wxyz[2])
  cos_t = np.clip(1.0 - 2.0 * (x * x + y * y), -1.0, 1.0)
  return float(np.degrees(np.arccos(cos_t)))


@dataclass
class DecoderMeta:
  joint_names: list[str]
  default_joint_pos: np.ndarray
  action_scale: np.ndarray
  stiffness: np.ndarray
  damping: np.ndarray
  term_widths: list[int]
  history_length: int
  latent_dim: int


def load_decoder_meta(decoder_onnx_path: str) -> DecoderMeta:
  model = onnx.load(decoder_onnx_path)
  meta = {kv.key: kv.value for kv in model.metadata_props}
  joint_names = _parse_csv_strs(meta["joint_names"])
  default_joint_pos = _parse_csv_floats(meta["default_joint_pos"])
  action_scale = _parse_csv_floats(meta["action_scale"])
  stiffness = _parse_csv_floats(meta["joint_stiffness"])
  damping = _parse_csv_floats(meta["joint_damping"])
  term_widths = _parse_csv_ints(meta["obs_term_widths"])
  hist_lengths = _parse_csv_ints(meta["observation_history_lengths"])
  history_length = hist_lengths[0]
  latent_dim = int(meta["latent_dim"])
  return DecoderMeta(
    joint_names=joint_names,
    default_joint_pos=default_joint_pos,
    action_scale=action_scale,
    stiffness=stiffness,
    damping=damping,
    term_widths=term_widths,
    history_length=history_length,
    latent_dim=latent_dim,
  )


@dataclass
class MotionClip:
  name: str
  joint_pos: np.ndarray  # (T, 29)
  joint_vel: np.ndarray  # (T, 29)
  root_pos_w: np.ndarray  # (T, 3)
  root_quat_w: np.ndarray  # (T, 4) wxyz
  root_lin_vel_w: np.ndarray  # (T, 3)
  root_ang_vel_w: np.ndarray  # (T, 3)

  @property
  def num_frames(self) -> int:
    return int(self.joint_pos.shape[0])


def load_clips(motion_glob: str, expected_joints: list[str]) -> list[MotionClip]:
  paths = sorted(glob.glob(os.path.expanduser(motion_glob)))
  if not paths:
    raise FileNotFoundError(f"No motion files matched: {motion_glob}")
  clips: list[MotionClip] = []
  for path in paths:
    data = np.load(path, allow_pickle=True)
    joints = [str(j) for j in data["joint_names"].tolist()]
    if joints != expected_joints:
      raise ValueError(f"Joint mismatch in {path}: {joints[:3]} vs {expected_joints[:3]}")
    clips.append(
      MotionClip(
        name=os.path.splitext(os.path.basename(path))[0],
        joint_pos=data["joint_pos"].astype(np.float32),
        joint_vel=data["joint_vel"].astype(np.float32),
        root_pos_w=data["root_pos_w"].astype(np.float32),
        root_quat_w=data["root_quat_w"].astype(np.float32),
        root_lin_vel_w=data["root_lin_vel_w"].astype(np.float32),
        root_ang_vel_w=data["root_ang_vel_w"].astype(np.float32),
      )
    )
  return clips


def build_g1_500hz_model(meta: DecoderMeta) -> tuple[mujoco.MjModel, dict[str, np.ndarray | int]]:
  """Build standalone 500 Hz CPU MuJoCo model matching Unitree G1 training physics."""
  entity = Entity(get_g1_robot_cfg())
  spec = entity.spec
  floor = spec.worldbody.add_geom()
  floor.name = "floor"
  floor.type = mujoco.mjtGeom.mjGEOM_PLANE
  floor.size = [0.0, 0.0, 0.05]
  floor.condim = 3
  floor.friction = [1.0, 0.005, 0.0001]
  spec.option.timestep = SIM_DT

  mj_model = spec.compile()

  # Map policy joint order -> MuJoCo qpos / qvel / ctrl indices.
  qpos_idx = np.zeros(len(meta.joint_names), dtype=np.int64)
  qvel_idx = np.zeros(len(meta.joint_names), dtype=np.int64)
  ctrl_idx = np.zeros(len(meta.joint_names), dtype=np.int64)

  # Build joint-name -> actuator index lookup.
  joint_to_act: dict[str, int] = {}
  for act_id in range(mj_model.nu):
    jnt_id = int(mj_model.actuator_trnid[act_id, 0])
    jnt_name = mujoco.mj_id2name(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jnt_id)
    if jnt_name:
      joint_to_act[jnt_name] = act_id

  for i, jname in enumerate(meta.joint_names):
    jid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_JOINT, jname)
    if jid < 0:
      raise KeyError(f"Joint '{jname}' not found in MuJoCo model")
    qpos_idx[i] = int(mj_model.jnt_qposadr[jid])
    qvel_idx[i] = int(mj_model.jnt_dofadr[jid])
    if jname not in joint_to_act:
      raise KeyError(f"Actuator for joint '{jname}' not found in MuJoCo model")
    ctrl_idx[i] = joint_to_act[jname]

  gyro_id = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_ang_vel")
  if gyro_id < 0:
    raise KeyError("Sensor 'imu_ang_vel' not found in MuJoCo model")
  gyro_adr = int(mj_model.sensor_adr[gyro_id])

  return mj_model, {
    "qpos_idx": qpos_idx,
    "qvel_idx": qvel_idx,
    "ctrl_idx": ctrl_idx,
    "gyro_adr": gyro_adr,
  }


def compute_motion_goal(
  clip: MotionClip,
  frame_idx: int,
  root_quat_cur: np.ndarray,
  yaw_align_quat: np.ndarray | None = None,
) -> np.ndarray:
  """Compute 640D motion goal matching supermimic.representations._assemble_goal."""
  offsets = np.arange(NUM_GOAL_FRAMES, dtype=np.int64) * GOAL_FRAME_STRIDE
  idx = np.minimum(frame_idx + offsets, clip.num_frames - 1)
  content = np.concatenate([clip.joint_pos[idx], clip.joint_vel[idx]], axis=-1).reshape(-1)
  target_quats = clip.root_quat_w[idx]
  if yaw_align_quat is not None:
    target_quats = _quat_mul(yaw_align_quat[None, :], target_quats)
  # Relative orientation in root frame: q_rel = q_root^-1 * q_target
  q_rel = _quat_mul(_quat_conj(root_quat_cur)[None, :], target_quats)
  rel_ori = _quat_to_rot6d(q_rel).reshape(-1)
  return np.concatenate([content, rel_ori], axis=-1).astype(np.float32)[None, :]


def pack_term_major(history: np.ndarray, term_widths: list[int]) -> np.ndarray:
  """Pack (H, 93) frame-major history into (1, H*93) term-major array."""
  parts = []
  off = 0
  for w in term_widths:
    parts.append(history[:, off : off + w].reshape(-1))
    off += w
  return np.concatenate(parts, axis=0).astype(np.float32)[None, :]


def read_proprio_frame(
  mj_data: mujoco.MjData,
  idx_map: dict[str, np.ndarray | int],
  meta: DecoderMeta,
  last_action: np.ndarray,
) -> np.ndarray:
  qpos_idx = idx_map["qpos_idx"]
  qvel_idx = idx_map["qvel_idx"]
  gyro_adr = int(idx_map["gyro_adr"])
  assert isinstance(qpos_idx, np.ndarray) and isinstance(qvel_idx, np.ndarray)
  root_quat = mj_data.qpos[3:7].astype(np.float32)
  proj_grav = _projected_gravity(root_quat)
  ang_vel = mj_data.sensordata[gyro_adr : gyro_adr + 3].astype(np.float32)
  q_rel = mj_data.qpos[qpos_idx].astype(np.float32) - meta.default_joint_pos
  dq = mj_data.qvel[qvel_idx].astype(np.float32)
  return np.concatenate([proj_grav, ang_vel, q_rel, dq, last_action], axis=0).astype(
    np.float32
  )


def reset_to_clip_frame(
  mj_model: mujoco.MjModel,
  mj_data: mujoco.MjData,
  idx_map: dict[str, np.ndarray | int],
  clip: MotionClip,
  frame_idx: int = 0,
) -> None:
  mujoco.mj_resetData(mj_model, mj_data)
  qpos_idx = idx_map["qpos_idx"]
  qvel_idx = idx_map["qvel_idx"]
  ctrl_idx = idx_map["ctrl_idx"]
  assert (
    isinstance(qpos_idx, np.ndarray)
    and isinstance(qvel_idx, np.ndarray)
    and isinstance(ctrl_idx, np.ndarray)
  )
  mj_data.qpos[0:3] = clip.root_pos_w[frame_idx]
  mj_data.qpos[3:7] = clip.root_quat_w[frame_idx]
  mj_data.qpos[qpos_idx] = clip.joint_pos[frame_idx]
  mj_data.qvel[0:3] = clip.root_lin_vel_w[frame_idx]
  mj_data.qvel[3:6] = clip.root_ang_vel_w[frame_idx]
  mj_data.qvel[qvel_idx] = clip.joint_vel[frame_idx]
  mj_data.ctrl[ctrl_idx] = clip.joint_pos[frame_idx]
  mujoco.mj_forward(mj_model, mj_data)


@dataclass
class EpisodeStats:
  label: str
  latent_hz: int
  steps_done: int
  steps_target: int
  fell: bool
  fall_reason: str
  mean_joint_err: float
  mean_z_err: float
  max_tilt_deg: float
  dec_p50_ms: float
  dec_p99_ms: float


def run_single_clip_eval(
  mj_model: mujoco.MjModel,
  idx_map: dict[str, np.ndarray | int],
  meta: DecoderMeta,
  enc_sess: ort.InferenceSession,
  dec_sess: ort.InferenceSession,
  clip: MotionClip,
  latent_hz: int,
  slew_alpha: float,
  action_delay_steps: int,
  max_steps: int,
) -> EpisodeStats:
  mj_data = mujoco.MjData(mj_model)
  reset_to_clip_frame(mj_model, mj_data, idx_map, clip, frame_idx=0)
  ctrl_idx = idx_map["ctrl_idx"]
  qpos_idx = idx_map["qpos_idx"]
  assert isinstance(ctrl_idx, np.ndarray) and isinstance(qpos_idx, np.ndarray)

  last_action = np.zeros(len(meta.joint_names), dtype=np.float32)
  first_obs = read_proprio_frame(mj_data, idx_map, meta, last_action)
  history = np.repeat(first_obs[None, :], meta.history_length, axis=0)

  action_queue: deque[np.ndarray] = deque(
    [np.zeros(len(meta.joint_names), dtype=np.float32)] * (action_delay_steps + 1),
    maxlen=action_delay_steps + 1,
  )

  update_every = max(1, CONTROL_HZ // latent_hz)
  n_steps = min(clip.num_frames - 1, max_steps)

  z_target = np.zeros((1, meta.latent_dim), dtype=np.float32)
  z_cmd = np.zeros((1, meta.latent_dim), dtype=np.float32)

  joint_errs: list[float] = []
  z_errs: list[float] = []
  dec_ms: list[float] = []
  max_tilt = 0.0
  fell = False
  fall_reason = ""
  steps_done = 0

  for t in range(n_steps):
    root_quat = mj_data.qpos[3:7].astype(np.float32)
    if t % update_every == 0:
      goal = compute_motion_goal(clip, t, root_quat)
      (z_target,) = enc_sess.run(["latent_z"], {"goal": goal})
      if t == 0:
        z_cmd = z_target.copy()
    z_cmd = (1.0 - slew_alpha) * z_cmd + slew_alpha * z_target

    obs_tm = pack_term_major(history, meta.term_widths)
    t0 = time.perf_counter()
    (action_out,) = dec_sess.run(["actions"], {"obs": obs_tm, "latent_z": z_cmd})
    dec_ms.append((time.perf_counter() - t0) * 1e3)
    action = action_out[0].astype(np.float32)
    last_action = action

    action_queue.append(action)
    applied_action = action_queue[0]
    q_target = meta.default_joint_pos + meta.action_scale * applied_action
    mj_data.ctrl[ctrl_idx] = q_target

    for _ in range(DECIMATION):
      mujoco.mj_step(mj_model, mj_data)

    next_obs = read_proprio_frame(mj_data, idx_map, meta, last_action)
    history[:-1] = history[1:]
    history[-1] = next_obs

    steps_done = t + 1
    q_cur = mj_data.qpos[qpos_idx].astype(np.float32)
    joint_errs.append(float(np.mean(np.abs(q_cur - clip.joint_pos[t + 1]))))
    z_cur = float(mj_data.qpos[2])
    z_errs.append(abs(z_cur - float(clip.root_pos_w[t + 1, 2])))
    tilt = _pelvis_tilt_deg(mj_data.qpos[3:7])
    max_tilt = max(max_tilt, tilt)

    if z_cur < 0.32:
      fell = True
      fall_reason = f"pelvis_z={z_cur:.2f}m"
      break
    if tilt > 65.0:
      fell = True
      fall_reason = f"tilt={tilt:.1f}deg"
      break

  return EpisodeStats(
    label=clip.name,
    latent_hz=latent_hz,
    steps_done=steps_done,
    steps_target=n_steps,
    fell=fell,
    fall_reason=fall_reason,
    mean_joint_err=float(np.mean(joint_errs)) if joint_errs else 0.0,
    mean_z_err=float(np.mean(z_errs)) if z_errs else 0.0,
    max_tilt_deg=max_tilt,
    dec_p50_ms=float(np.percentile(dec_ms, 50)) if dec_ms else 0.0,
    dec_p99_ms=float(np.percentile(dec_ms, 99)) if dec_ms else 0.0,
  )


def run_cross_motion_switch_test(
  mj_model: mujoco.MjModel,
  idx_map: dict[str, np.ndarray | int],
  meta: DecoderMeta,
  enc_sess: ort.InferenceSession,
  dec_sess: ort.InferenceSession,
  clips: list[MotionClip],
  latent_hz: int,
  slew_alpha: float,
  action_delay_steps: int,
  segment_sec: float = 4.0,
) -> EpisodeStats:
  """Run continuous cross-motion switching + dual-stage watchdog disconnect test."""
  mj_data = mujoco.MjData(mj_model)
  stand_clip = clips[0]
  reset_to_clip_frame(mj_model, mj_data, idx_map, stand_clip, frame_idx=0)
  ctrl_idx = idx_map["ctrl_idx"]
  qpos_idx = idx_map["qpos_idx"]
  assert isinstance(ctrl_idx, np.ndarray) and isinstance(qpos_idx, np.ndarray)

  # Precompute canonical safe standing latent z_stand from frame 0 of clip 0.
  stand_goal = compute_motion_goal(stand_clip, 0, stand_clip.root_quat_w[0])
  (z_stand,) = enc_sess.run(["latent_z"], {"goal": stand_goal})

  # Sequence: all clips in order, then return to stand, then 3s simulated disconnect watchdog.
  seg_steps = int(round(segment_sec * CONTROL_HZ))
  schedule: list[tuple[str, MotionClip | None, int]] = []
  for c in clips:
    schedule.append((c.name, c, min(seg_steps, c.num_frames - 1)))
  schedule.append(("watchdog_disconnect->z_stand", None, int(3.0 * CONTROL_HZ)))

  last_action = np.zeros(len(meta.joint_names), dtype=np.float32)
  first_obs = read_proprio_frame(mj_data, idx_map, meta, last_action)
  history = np.repeat(first_obs[None, :], meta.history_length, axis=0)
  action_queue: deque[np.ndarray] = deque(
    [np.zeros(len(meta.joint_names), dtype=np.float32)] * (action_delay_steps + 1),
    maxlen=action_delay_steps + 1,
  )

  update_every = max(1, CONTROL_HZ // latent_hz)
  z_target = z_stand.copy()
  z_cmd = z_stand.copy()
  total_target = sum(s for _, _, s in schedule)
  steps_done = 0
  max_tilt = 0.0
  fell = False
  fall_reason = ""
  dec_ms: list[float] = []
  joint_errs: list[float] = []
  z_errs: list[float] = []

  for seg_name, clip, n_seg in schedule:
    yaw_align: np.ndarray | None = None
    if clip is not None:
      yaw_cur = _quat_to_yaw(mj_data.qpos[3:7])
      yaw_ref = _quat_to_yaw(clip.root_quat_w[0])
      yaw_align = _yaw_quat(yaw_cur - yaw_ref)
    z_at_disconnect = z_target.copy()

    for local_t in range(n_seg):
      root_quat = mj_data.qpos[3:7].astype(np.float32)
      if clip is not None:
        if local_t % update_every == 0:
          goal = compute_motion_goal(clip, local_t, root_quat, yaw_align_quat=yaw_align)
          (z_target,) = enc_sess.run(["latent_z"], {"goal": goal})
      else:
        # Dual-stage watchdog: <200ms hold; 200ms..1200ms ramp to z_stand; >1200ms z_stand.
        dt_lost = local_t * CONTROL_DT
        if dt_lost < 0.2:
          z_target = z_at_disconnect
        elif dt_lost < 1.2:
          frac = (dt_lost - 0.2) / 1.0
          z_target = (1.0 - frac) * z_at_disconnect + frac * z_stand
        else:
          z_target = z_stand

      z_cmd = (1.0 - slew_alpha) * z_cmd + slew_alpha * z_target
      obs_tm = pack_term_major(history, meta.term_widths)
      t0 = time.perf_counter()
      (action_out,) = dec_sess.run(["actions"], {"obs": obs_tm, "latent_z": z_cmd})
      dec_ms.append((time.perf_counter() - t0) * 1e3)
      action = action_out[0].astype(np.float32)
      last_action = action

      action_queue.append(action)
      q_target = meta.default_joint_pos + meta.action_scale * action_queue[0]
      mj_data.ctrl[ctrl_idx] = q_target

      for _ in range(DECIMATION):
        mujoco.mj_step(mj_model, mj_data)

      next_obs = read_proprio_frame(mj_data, idx_map, meta, last_action)
      history[:-1] = history[1:]
      history[-1] = next_obs

      steps_done += 1
      z_cur = float(mj_data.qpos[2])
      tilt = _pelvis_tilt_deg(mj_data.qpos[3:7])
      max_tilt = max(max_tilt, tilt)
      if clip is not None:
        q_cur = mj_data.qpos[qpos_idx].astype(np.float32)
        joint_errs.append(float(np.mean(np.abs(q_cur - clip.joint_pos[local_t + 1]))))
        z_errs.append(abs(z_cur - float(clip.root_pos_w[local_t + 1, 2])))

      if z_cur < 0.32:
        fell = True
        fall_reason = f"{seg_name}@{local_t}: pelvis_z={z_cur:.2f}m"
        break
      if tilt > 65.0:
        fell = True
        fall_reason = f"{seg_name}@{local_t}: tilt={tilt:.1f}deg"
        break
    if fell:
      break

  return EpisodeStats(
    label="CROSS_SWITCH+WATCHDOG",
    latent_hz=latent_hz,
    steps_done=steps_done,
    steps_target=total_target,
    fell=fell,
    fall_reason=fall_reason,
    mean_joint_err=float(np.mean(joint_errs)) if joint_errs else 0.0,
    mean_z_err=float(np.mean(z_errs)) if z_errs else 0.0,
    max_tilt_deg=max_tilt,
    dec_p50_ms=float(np.percentile(dec_ms, 50)) if dec_ms else 0.0,
    dec_p99_ms=float(np.percentile(dec_ms, 99)) if dec_ms else 0.0,
  )


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--ckpt-dir",
    type=str,
    required=True,
    help="Directory containing decoder.onnx and enc_motion.onnx.",
  )
  parser.add_argument(
    "--motion-glob",
    type=str,
    default="~/HumanoidProjects/supermimic/motions/m1_mini5/*.npz",
    help="Glob pattern for 50 Hz .npz motion clips.",
  )
  parser.add_argument(
    "--latent-hz",
    type=int,
    nargs="+",
    default=[50, 10, 5],
    help="System 1 latent command rates (Hz) to benchmark.",
  )
  parser.add_argument(
    "--slew-alpha",
    type=float,
    default=0.5,
    help="50 Hz first-order latent slewing coefficient in (0, 1].",
  )
  parser.add_argument(
    "--action-delay-ms",
    type=float,
    default=0.0,
    help="Simulated control latency in milliseconds (e.g., 0 or 20).",
  )
  parser.add_argument(
    "--max-steps",
    type=int,
    default=500,
    help="Max 50 Hz control steps per clip (default: 500 = 10s).",
  )
  parser.add_argument(
    "--switch-test",
    action="store_true",
    help="Also run continuous cross-motion switching + watchdog recovery test.",
  )
  args = parser.parse_args()

  dec_path = os.path.join(args.ckpt_dir, "decoder.onnx")
  enc_path = os.path.join(args.ckpt_dir, "enc_motion.onnx")
  meta = load_decoder_meta(dec_path)
  clips = load_clips(args.motion_glob, meta.joint_names)
  mj_model, idx_map = build_g1_500hz_model(meta)

  sess_opts = ort.SessionOptions()
  sess_opts.intra_op_num_threads = 1
  enc_sess = ort.InferenceSession(enc_path, sess_opts, providers=["CPUExecutionProvider"])
  dec_sess = ort.InferenceSession(dec_path, sess_opts, providers=["CPUExecutionProvider"])

  delay_steps = int(round(args.action_delay_ms / (CONTROL_DT * 1000.0)))
  print(
    f"[INFO] 500 Hz MuJoCo Sim-to-Sim | clips={len(clips)} | "
    f"slew_alpha={args.slew_alpha} | delay={args.action_delay_ms:.0f}ms ({delay_steps} steps)"
  )
  print(
    f"{'Clip / Test':<24s} | {'Hz':>3s} | {'Survived':>11s} | {'Status':<18s} | "
    f"{'q_err':>6s} | {'z_err':>6s} | {'tilt':>6s} | {'dec p50/p99':>13s}"
  )
  print("-" * 108)

  for hz in args.latent_hz:
    # At 50 Hz single-clip tracking use direct alpha=1.0 unless user overrides;
    # at lower rates or switching use args.slew_alpha for smooth interpolation.
    clip_alpha = 1.0 if hz == 50 else args.slew_alpha
    for clip in clips:
      st = run_single_clip_eval(
        mj_model,
        idx_map,
        meta,
        enc_sess,
        dec_sess,
        clip,
        latent_hz=hz,
        slew_alpha=clip_alpha,
        action_delay_steps=delay_steps,
        max_steps=args.max_steps,
      )
      status = "OK" if not st.fell else f"FELL({st.fall_reason})"
      print(
        f"{st.label:<24s} | {st.latent_hz:3d} | "
        f"{st.steps_done:4d}/{st.steps_target:<4d} ({st.steps_done/50.0:4.1f}s) | "
        f"{status:<18s} | {st.mean_joint_err:6.3f} | {st.mean_z_err:6.3f} | "
        f"{st.max_tilt_deg:5.1f}d | {st.dec_p50_ms:5.2f}/{st.dec_p99_ms:5.2f}ms"
      )
    if args.switch_test:
      st = run_cross_motion_switch_test(
        mj_model,
        idx_map,
        meta,
        enc_sess,
        dec_sess,
        clips,
        latent_hz=hz,
        slew_alpha=args.slew_alpha,
        action_delay_steps=delay_steps,
      )
      status = "OK" if not st.fell else f"FELL({st.fall_reason})"
      print(
        f"{st.label:<24s} | {st.latent_hz:3d} | "
        f"{st.steps_done:4d}/{st.steps_target:<4d} ({st.steps_done/50.0:4.1f}s) | "
        f"{status:<18s} | {st.mean_joint_err:6.3f} | {st.mean_z_err:6.3f} | "
        f"{st.max_tilt_deg:5.1f}d | {st.dec_p50_ms:5.2f}/{st.dec_p99_ms:5.2f}ms"
      )
    print("-" * 108)


if __name__ == "__main__":
  main()
