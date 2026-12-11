"""Verify frame-by-frame parity between PyTorch MultiEncoderAE and split ONNX.

Supports two workflows for the M1 Gate-1 numerical verification check (< 1e-5):

1. Synthetic self-test (no checkpoint required):
     uv run src/supermimic/scripts/verify_split_onnx.py --synthetic

2. Real checkpoint export + verification (infers dims from actor.pt):
     uv run src/supermimic/scripts/verify_split_onnx.py \
       --actor-ckpt logs/SuperMimic-GenCoord-G1/<run>/actor.pt \
       --out-dir logs/SuperMimic-GenCoord-G1/<run>/split_onnx
"""

from __future__ import annotations

import argparse
import os
import tempfile
import time
from collections import OrderedDict

import numpy as np
import onnxruntime as ort
import torch
from tensordict import TensorDict

from supermimic.models import MultiEncoderAE
from supermimic.runners.exporter import export_split_actor_as_onnx
from supermimic.tasks.task_spec import TaskSpec

# Default Unitree G1 29-DoF proprio term widths:
# [projected_gravity(3), base_ang_vel(3), joint_pos(29), joint_vel(29), last_action(29)]
DEFAULT_G1_PROPRIO_WIDTHS = [3, 3, 29, 29, 29]


def _temporal_to_term_major(
  history: torch.Tensor, term_widths: list[int]
) -> torch.Tensor:
  """Convert (B, H, obs_dim) frame-major history to mjlab term-major (B, H*obs_dim)."""
  parts = []
  off = 0
  for w in term_widths:
    parts.append(history[..., off : off + w].reshape(history.shape[0], -1))
    off += w
  return torch.cat(parts, dim=-1)


def _infer_linear_layers(
  state_dict: dict[str, torch.Tensor], prefix: str
) -> list[tuple[int, int]]:
  """Return ordered ``[(out_features, in_features), ...]`` for Linear layers under prefix."""
  indexed: list[tuple[int, tuple[int, int]]] = []
  for k, v in state_dict.items():
    if not k.startswith(prefix) or not k.endswith(".weight") or v.ndim != 2:
      continue
    idx_str = k[len(prefix) :].split(".", 1)[0]
    if idx_str.isdigit():
      indexed.append((int(idx_str), (int(v.shape[0]), int(v.shape[1]))))
  indexed.sort(key=lambda item: item[0])
  return [shape for _, shape in indexed]


def _build_actor_from_state_dict(
  state_dict: dict[str, torch.Tensor],
) -> MultiEncoderAE:
  """Reconstruct a MultiEncoderAE directly from an ``actor.pt`` state_dict."""
  obs_dim = int(state_dict["obs_normalizer._mean"].shape[-1])
  dec_layers = _infer_linear_layers(state_dict, "decoder.")
  if not dec_layers:
    raise ValueError("Could not find decoder linear layers in actor state_dict")
  hidden_dims = tuple(out_f for out_f, _ in dec_layers[:-1])
  action_dim = dec_layers[-1][0]
  dec_in_dim = dec_layers[0][1]

  # Discover task names in checkpoint order from encoders.<name>.* keys.
  task_names = list(
    OrderedDict.fromkeys(
      k.split(".")[1] for k in state_dict if k.startswith("encoders.")
    )
  )
  if not task_names:
    raise ValueError("Could not find any encoders.<task>.* keys in actor state_dict")

  def _unused_extract(*args, **kwargs):
    raise AssertionError("extract_training_goal is not used during ONNX verification")

  task_specs: list[TaskSpec] = []
  latent_dim: int | None = None
  for name in task_names:
    enc_layers = _infer_linear_layers(state_dict, f"encoders.{name}.")
    goal_dim = enc_layers[0][1]
    enc_out_dim = enc_layers[-1][0]
    if latent_dim is None:
      latent_dim = enc_out_dim
    elif enc_out_dim != latent_dim:
      raise ValueError(
        f"Inconsistent latent_dim for task '{name}': {enc_out_dim} vs {latent_dim}"
      )
    task_specs.append(
      TaskSpec(name=name, goal_dim=goal_dim, extract_training_goal=_unused_extract)
    )

  assert latent_dim is not None
  hist_flat = dec_in_dim - latent_dim
  if hist_flat <= 0 or hist_flat % obs_dim != 0:
    raise ValueError(
      f"Cannot infer history_length: decoder_in={dec_in_dim}, "
      f"latent_dim={latent_dim}, obs_dim={obs_dim}"
    )
  history_length = hist_flat // obs_dim

  slot_mix = {task_names[0]: 1.0}
  actor = MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=action_dim,
    task_specs=task_specs,
    slot_mix=slot_mix,
    latent_dim=latent_dim,
    hidden_dims=hidden_dims,
    latent_bc_weight=0.0,
    history_length=history_length,
  )
  actor.load_state_dict(state_dict, strict=True)
  actor.eval()
  return actor


def _build_synthetic_g1_actor(history_length: int = 10) -> MultiEncoderAE:
  """Create a synthetic Unitree G1 proprio MultiEncoderAE with populated normalizers."""
  torch.manual_seed(0)

  def _unused_extract(*args, **kwargs):
    raise AssertionError("unused")

  obs_dim = sum(DEFAULT_G1_PROPRIO_WIDTHS)
  specs = [
    TaskSpec(name="motion", goal_dim=640, extract_training_goal=_unused_extract),
    TaskSpec(name="velocity", goal_dim=3, extract_training_goal=_unused_extract),
  ]
  actor = MultiEncoderAE(
    obs_dim=obs_dim,
    action_dim=29,
    task_specs=specs,
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=32,
    hidden_dims=(256, 128),
    latent_bc_weight=0.0,
    history_length=history_length,
  )
  actor.train()
  for _ in range(5):
    actor.update_normalization(
      TensorDict(
        {
          "history": torch.randn(32, history_length, obs_dim) * 2.0 + 0.5,
          "goal_motion": torch.randn(32, 640) * 1.5 - 0.3,
          "goal_velocity": torch.randn(32, 3) * 1.0 + 0.1,
        },
        batch_size=[32],
      )
    )
  actor.eval()
  return actor


def verify_actor(
  actor: MultiEncoderAE,
  out_dir: str,
  term_widths: list[int],
  num_frames: int = 50,
  tol: float = 1e-5,
) -> bool:
  """Export split ONNX models and run frame-by-frame ORT parity + latency checks."""
  os.makedirs(out_dir, exist_ok=True)
  exported = export_split_actor_as_onnx(
    actor=actor,
    path=out_dir,
    term_widths=term_widths,
  )
  dec_path = os.path.join(out_dir, "decoder.onnx")
  dec_sess = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])

  print(f"[INFO] Exported {len(exported)} ONNX files to: {out_dir}")
  print(
    f"[INFO] Actor config: obs_dim={actor.obs_dim}, history_length={actor.history_length}, "
    f"latent_dim={actor.latent_dim}, term_widths={term_widths}"
  )

  all_ok = True
  torch.manual_seed(1234)
  for ts in actor.task_specs:
    enc_path = os.path.join(out_dir, f"enc_{ts.name}.onnx")
    enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    actor.set_slot_mix({ts.name: 1.0})

    max_action_err = 0.0
    max_latent_abs = 0.0
    enc_times_ms: list[float] = []
    dec_times_ms: list[float] = []

    for _ in range(num_frames):
      history = torch.randn(1, actor.history_length, actor.obs_dim)
      goals = {spec.name: torch.randn(1, spec.goal_dim) for spec in actor.task_specs}
      obs_td = TensorDict(
        {"history": history, **{f"goal_{k}": v for k, v in goals.items()}},
        batch_size=[1],
      )
      term_major_obs = _temporal_to_term_major(history, term_widths)

      with torch.no_grad():
        ref_action = actor(obs_td).numpy()

      t0 = time.perf_counter()
      (z_ort,) = enc_sess.run(["latent_z"], {"goal": goals[ts.name].numpy()})
      t1 = time.perf_counter()
      (action_ort,) = dec_sess.run(
        ["actions"], {"obs": term_major_obs.numpy(), "latent_z": z_ort}
      )
      t2 = time.perf_counter()

      enc_times_ms.append((t1 - t0) * 1e3)
      dec_times_ms.append((t2 - t1) * 1e3)
      max_action_err = max(
        max_action_err, float(np.max(np.abs(action_ort - ref_action)))
      )
      max_latent_abs = max(max_latent_abs, float(np.max(np.abs(z_ort))))

    passed = max_action_err < tol and max_latent_abs <= 1.0 + 1e-6
    status = "PASS" if passed else "FAIL"
    print(
      f"[{status}] task={ts.name:<10s} | frames={num_frames} | "
      f"max_abs_err={max_action_err:.3e} (tol={tol:.1e}) | "
      f"max|z|={max_latent_abs:.6f} | "
      f"enc_p50={np.median(enc_times_ms):.3f}ms | dec_p50={np.median(dec_times_ms):.3f}ms"
    )
    all_ok = all_ok and passed

  return all_ok


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument(
    "--actor-ckpt",
    type=str,
    default=None,
    help="Path to a trained actor.pt checkpoint.",
  )
  parser.add_argument(
    "--synthetic",
    action="store_true",
    help="Run self-test on a synthetic Unitree G1 proprio (H=10) actor.",
  )
  parser.add_argument(
    "--out-dir",
    type=str,
    default=None,
    help="Directory to write decoder.onnx and enc_<task>.onnx (default: temp dir).",
  )
  parser.add_argument(
    "--term-widths",
    type=int,
    nargs="+",
    default=DEFAULT_G1_PROPRIO_WIDTHS,
    help="Proprio observation term widths matching mjlab term-major layout.",
  )
  parser.add_argument(
    "--num-frames",
    type=int,
    default=50,
    help="Number of random test frames to verify per task.",
  )
  parser.add_argument(
    "--tol",
    type=float,
    default=1e-5,
    help="Maximum allowed absolute error between PyTorch and split ONNX.",
  )
  args = parser.parse_args()

  if not args.synthetic and args.actor_ckpt is None:
    parser.error("Specify either --actor-ckpt <path> or --synthetic.")

  if args.synthetic:
    actor = _build_synthetic_g1_actor(history_length=10)
  else:
    state_dict = torch.load(args.actor_ckpt, map_location="cpu", weights_only=True)
    actor = _build_actor_from_state_dict(state_dict)

  if sum(args.term_widths) != actor.obs_dim:
    raise SystemExit(
      f"[ERROR] sum(--term-widths)={sum(args.term_widths)} != actor.obs_dim={actor.obs_dim}. "
      "Pass --term-widths matching the checkpoint's obs terms."
    )

  if args.out_dir is not None:
    ok = verify_actor(actor, args.out_dir, args.term_widths, args.num_frames, args.tol)
  else:
    with tempfile.TemporaryDirectory(prefix="supermimic_split_onnx_") as tmpdir:
      ok = verify_actor(actor, tmpdir, args.term_widths, args.num_frames, args.tol)

  if not ok:
    raise SystemExit(1)


if __name__ == "__main__":
  main()
