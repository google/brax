# Copyright 2026 The Brax Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for training wrappers."""

import functools

from absl.testing import absltest
from brax import envs
from brax.envs.base import Env, State
from brax.envs.wrappers import training
import jax
import jax.numpy as jp
import numpy as np


class _IndexEnv(Env):
  """Env whose metric tracks its own step index."""

  def __init__(self, report_metrics: bool = True):
    self.report_metrics = report_metrics

  def reset(self, rng: jax.Array) -> State:
    zero = jp.zeros(rng.shape[:-1])
    metrics = {'index': zero, 'reward': zero} if self.report_metrics else {}
    return State(
        pipeline_state=None,
        obs=zero,
        reward=zero,
        done=zero,
        metrics=metrics,
        info={'index': jp.zeros(rng.shape[:-1], dtype=jp.int32)},
    )

  def step(self, state: State, action: jax.Array) -> State:
    index = state.info['index'] + 1
    reward = jp.ones_like(state.reward)
    metrics = (
        {'index': index.astype(jp.float32), 'reward': reward}
        if self.report_metrics
        else {}
    )
    nstate = state.replace(reward=reward, metrics=metrics)
    nstate.info['index'] = index
    return nstate

  @property
  def observation_size(self):
    return ()

  @property
  def action_size(self) -> int:
    return 1

  @property
  def backend(self) -> str:
    return 'mjx'


class TrainingTest(absltest.TestCase):

  def test_domain_randomization_wrapper(self):
    def rand(sys, rng):
      @jax.vmap
      def get_offset(rng):
        offset = jax.random.uniform(rng, shape=(3,), minval=-0.1, maxval=0.1)
        pos = sys.link.transform.pos.at[0].set(offset)
        return pos

      sys_v = sys.tree_replace({'link.inertia.transform.pos': get_offset(rng)})
      in_axes = jax.tree.map(lambda x: None, sys)
      in_axes = in_axes.tree_replace({'link.inertia.transform.pos': 0})
      return sys_v, in_axes

    env = envs.create('ant')
    rng = jax.random.PRNGKey(0)
    rng = jax.random.split(rng, 256)
    env = training.wrap(
        env,
        episode_length=200,
        randomization_fn=functools.partial(rand, rng=rng),
    )

    # set the same key across the batch for env.reset so that only the
    # randomization wrapper creates variability in the env.step
    key = jp.zeros((256, 2), dtype=jp.uint32)
    state = jax.jit(env.reset)(key)
    self.assertEqual(state.pipeline_state.q[:, 0].shape[0], 256)
    self.assertEqual(np.unique(state.pipeline_state.q[:, 0]).shape[0], 1)

    # test that the DomainRandomizationWrapper creates variability in env.step
    state = jax.jit(env.step)(state, jp.zeros((256, env.sys.act_size())))
    self.assertEqual(state.pipeline_state.q[:, 0].shape[0], 256)
    self.assertEqual(np.unique(state.pipeline_state.q[:, 0]).shape[0], 256)

  def test_episode_wrapper_sums_metrics_over_action_repeat(self):
    action_repeat = 4
    env = training.EpisodeWrapper(
        _IndexEnv(), episode_length=100, action_repeat=action_repeat
    )

    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    state = jax.jit(env.step)(state, jp.zeros(1))

    # The env reports index i on its i-th step, so k repeated actions yield the
    # sum 1 + 2 + ... + k rather than only the last sub-step value k.
    expected = action_repeat * (action_repeat + 1) / 2
    self.assertEqual(float(state.reward), action_repeat)
    self.assertEqual(float(state.metrics['index']), expected)
    self.assertEqual(float(state.metrics['reward']), action_repeat)
    self.assertEqual(float(state.info['episode_metrics']['index']), expected)
    # A metric named 'reward' is already covered by sum_reward, so it must not
    # be added to episode_metrics a second time.
    self.assertEqual(float(state.info['episode_metrics']['reward']), 0.0)

  def test_episode_wrapper_sums_metrics_with_batch_dim(self):
    action_repeat = 3
    env = training.EpisodeWrapper(
        _IndexEnv(), episode_length=100, action_repeat=action_repeat
    )

    rng = jax.random.split(jax.random.PRNGKey(0), 5)
    state = jax.jit(env.reset)(rng)
    state = jax.jit(env.step)(state, jp.zeros((5, 1)))

    # Sub-steps are stacked on the leading axis, so a batched state keeps its
    # batch dimension after the sum.
    self.assertEqual(state.metrics['index'].shape, (5,))
    np.testing.assert_allclose(
        np.asarray(state.metrics['index']),
        np.full(5, action_repeat * (action_repeat + 1) / 2),
    )

  def test_episode_wrapper_resets_episode_metrics_after_done(self):
    action_repeat = 4
    env = training.EpisodeWrapper(
        _IndexEnv(),
        episode_length=2 * action_repeat,
        action_repeat=action_repeat,
    )

    step = jax.jit(env.step)
    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    for _ in range(2):
      state = step(state, jp.zeros(1))

    # Both sub-step sums land in the episode: 1+2+3+4 and 5+6+7+8.
    self.assertTrue(bool(state.done))
    self.assertEqual(float(state.info['episode_metrics']['index']), 36.0)
    self.assertEqual(float(state.info['episode_metrics']['sum_reward']), 8.0)

    state = step(state, jp.zeros(1))

    # Once the episode is done, the running episode metrics start over: indexes
    # 9+10+11+12 for this step, and only this step's reward.
    self.assertEqual(float(state.info['episode_metrics']['index']), 42.0)
    self.assertEqual(float(state.info['episode_metrics']['sum_reward']), 4.0)

  def test_episode_wrapper_without_metrics(self):
    action_repeat = 3
    env = training.EpisodeWrapper(
        _IndexEnv(report_metrics=False),
        episode_length=100,
        action_repeat=action_repeat,
    )

    state = jax.jit(env.reset)(jax.random.PRNGKey(0))
    state = jax.jit(env.step)(state, jp.zeros(1))

    self.assertEqual(float(state.reward), action_repeat)
    self.assertEmpty(state.metrics)
    self.assertEqual(float(state.info['steps']), action_repeat)
    self.assertEqual(
        set(state.info['episode_metrics']), {'sum_reward', 'length'}
    )


if __name__ == '__main__':
  absltest.main()
