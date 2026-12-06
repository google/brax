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

"""Tests for brax training acting."""

from absl.testing import absltest
from brax.training import acting


class EvaluationUnrollTest(absltest.TestCase):

  def test_rounds_up_to_action_repeat_boundary(self):
    cases = {
        (6, 2): (3, 6),
        (5, 2): (3, 6),
        (1, 2): (1, 2),
        (7, 3): (3, 9),
    }
    for (episode_length, action_repeat), expected in cases.items():
      with self.subTest(
          episode_length=episode_length, action_repeat=action_repeat
      ):
        self.assertEqual(
            acting._evaluation_unroll(episode_length, action_repeat), expected
        )


if __name__ == "__main__":
  absltest.main()
