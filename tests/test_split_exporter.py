"""Tests for split ONNX export (standalone decoder.onnx + enc_<task>.onnx)."""

from __future__ import annotations

import os

import pytest
import torch
from tensordict import TensorDict

from supermimic.models import MultiEncoderAE
from supermimic.runners.exporter import (
  _DecoderOnlyOnnx,
  _EncoderOnlyOnnx,
  _SingleEncoderOnnx,
  export_decoder_as_onnx,
  export_encoder_as_onnx,
  export_split_actor_as_onnx,
)
from tests.conftest import (
  ACTION_DIM,
  LATENT_DIM,
  MOTION_GOAL_DIM,
  VELOCITY_GOAL_DIM,
  make_actor_specs,
)

# Unitree G1 proprio layout: [proj_grav(3), ang_vel(3), qj(29), vj(29), last_a(29)] = 93
PROPRIO_TERM_WIDTHS = [3, 3, 29, 29, 29]
PROPRIO_OBS_DIM = sum(PROPRIO_TERM_WIDTHS)


def _temporal_to_term_major(
  history: torch.Tensor, term_widths: list[int]
) -> torch.Tensor:
  """Inverse of ``term_major_to_temporal``: (B, H, obs_dim) → term-major (B, H*obs_dim)."""
  parts = []
  off = 0
  for w in term_widths:
    # (B, H, w) → (B, H * w)
    parts.append(history[..., off : off + w].reshape(history.shape[0], -1))
    off += w
  return torch.cat(parts, dim=-1)


def _make_trained_actor(history_length: int = 10) -> MultiEncoderAE:
  torch.manual_seed(42)
  actor = MultiEncoderAE(
    obs_dim=PROPRIO_OBS_DIM,
    action_dim=ACTION_DIM,
    task_specs=make_actor_specs(),
    slot_mix={"motion": 0.5, "velocity": 0.5},
    latent_dim=LATENT_DIM,
    hidden_dims=(64, 32),
    latent_bc_weight=0.1,
    history_length=history_length,
  )
  # Populate non-trivial normalizer statistics so normalization parity is tested.
  actor.train()
  for _ in range(5):
    td = TensorDict(
      {
        "history": torch.randn(32, history_length, PROPRIO_OBS_DIM) * 2.5 + 0.7,
        "goal_motion": torch.randn(32, MOTION_GOAL_DIM) * 1.8 - 0.4,
        "goal_velocity": torch.randn(32, VELOCITY_GOAL_DIM) * 1.2 + 0.2,
      },
      batch_size=[32],
    )
    actor.update_normalization(td)
  actor.eval()
  return actor


class TestSplitWrappers:
  @pytest.mark.parametrize("history_length", [1, 10])
  @pytest.mark.parametrize("task_name", ["motion", "velocity"])
  def test_pytorch_wrapper_matches_actor_and_monolithic(
    self, history_length: int, task_name: str
  ) -> None:
    actor = _make_trained_actor(history_length=history_length)
    actor.set_slot_mix({task_name: 1.0})

    batch = 8
    history = torch.randn(batch, history_length, PROPRIO_OBS_DIM)
    goal_motion = torch.randn(batch, MOTION_GOAL_DIM)
    goal_velocity = torch.randn(batch, VELOCITY_GOAL_DIM)
    goal = goal_motion if task_name == "motion" else goal_velocity

    obs_td = TensorDict(
      {
        "history": history,
        "goal_motion": goal_motion,
        "goal_velocity": goal_velocity,
      },
      batch_size=[batch],
    )
    term_major_obs = _temporal_to_term_major(history, PROPRIO_TERM_WIDTHS)

    enc = _EncoderOnlyOnnx(actor, task_name).eval()
    dec = _DecoderOnlyOnnx(actor, PROPRIO_TERM_WIDTHS).eval()
    mono = _SingleEncoderOnnx(actor, task_name, PROPRIO_TERM_WIDTHS).eval()

    with torch.no_grad():
      ref_actions = actor(obs_td)
      mono_actions = mono(torch.cat([term_major_obs, goal], dim=-1))
      z = enc(goal)
      split_actions = dec(term_major_obs, z)

    assert z.shape == (batch, LATENT_DIM)
    assert torch.all(z.abs() <= 1.0 + 1e-6)
    assert torch.allclose(split_actions, ref_actions, atol=1e-6)
    assert torch.allclose(split_actions, mono_actions, atol=1e-6)

  def test_invalid_term_widths_raises(self) -> None:
    actor = _make_trained_actor(history_length=4)
    with pytest.raises(ValueError, match="sum\\(term_widths\\)"):
      _DecoderOnlyOnnx(actor, [3, 3, 10])

  def test_unknown_task_raises(self) -> None:
    actor = _make_trained_actor(history_length=4)
    with pytest.raises(KeyError, match="Unknown task"):
      _EncoderOnlyOnnx(actor, "nonexistent")


class TestSplitOnnxExport:
  def test_export_preserves_live_actor_training_mode(self, tmp_path) -> None:
    actor = _make_trained_actor(history_length=4)
    actor.train()
    paths = export_split_actor_as_onnx(
      actor=actor,
      path=str(tmp_path),
      term_widths=PROPRIO_TERM_WIDTHS,
    )
    assert actor.training
    assert [os.path.basename(p) for p in paths] == [
      "decoder.onnx",
      "enc_motion.onnx",
      "enc_velocity.onnx",
    ]
    for p in paths:
      assert os.path.isfile(p)
      assert os.path.getsize(p) > 0

  @pytest.mark.parametrize("task_name", ["motion", "velocity"])
  def test_onnxruntime_frame_by_frame_parity(self, tmp_path, task_name: str) -> None:
    ort = pytest.importorskip("onnxruntime")
    actor = _make_trained_actor(history_length=10)
    actor.set_slot_mix({task_name: 1.0})

    dec_path = export_decoder_as_onnx(
      actor=actor,
      path=str(tmp_path),
      term_widths=PROPRIO_TERM_WIDTHS,
    )
    enc_path = export_encoder_as_onnx(
      actor=actor,
      task_name=task_name,
      path=str(tmp_path),
    )

    enc_sess = ort.InferenceSession(enc_path, providers=["CPUExecutionProvider"])
    dec_sess = ort.InferenceSession(dec_path, providers=["CPUExecutionProvider"])

    goal_dim = MOTION_GOAL_DIM if task_name == "motion" else VELOCITY_GOAL_DIM
    max_err = 0.0
    for _ in range(20):
      history = torch.randn(1, 10, PROPRIO_OBS_DIM)
      goal_m = torch.randn(1, MOTION_GOAL_DIM)
      goal_v = torch.randn(1, VELOCITY_GOAL_DIM)
      goal = goal_m if task_name == "motion" else goal_v
      assert goal.shape[-1] == goal_dim

      obs_td = TensorDict(
        {"history": history, "goal_motion": goal_m, "goal_velocity": goal_v},
        batch_size=[1],
      )
      term_major_obs = _temporal_to_term_major(history, PROPRIO_TERM_WIDTHS)

      with torch.no_grad():
        ref_action = actor(obs_td).numpy()

      (z_ort,) = enc_sess.run(["latent_z"], {"goal": goal.numpy()})
      (action_ort,) = dec_sess.run(
        ["actions"], {"obs": term_major_obs.numpy(), "latent_z": z_ort}
      )

      assert z_ort.shape == (1, LATENT_DIM)
      assert float(abs(z_ort).max()) <= 1.0 + 1e-6
      frame_err = float(abs(action_ort - ref_action).max())
      max_err = max(max_err, frame_err)

    assert max_err < 1e-5, f"Max PyTorch vs split-ONNX error {max_err:.3e} >= 1e-5"
