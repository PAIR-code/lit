"""Unit tests for penguin_model security validations."""

import os
import shutil
from unittest import mock

from absl.testing import absltest
from lit_nlp.examples.penguin import model as penguin_model


class PenguinModelTest(absltest.TestCase):
  """Unit tests for PenguinModel path validation and safe loading."""

  def test_blocks_untrusted_urls(self):
    for url in [
        "http://attacker.example:8000/evil.h5",
        "https://attacker.example/evil.keras",
        "https://storage.googleapis.com/what-if-tool-resources/../evil/evil.h5",
        "https://storage.googleapis.com@attacker.example/what-if-tool-resources/evil.h5",
        "https://storage.googleapis.com/other-bucket/evil.keras",
        "https://storage.googleapis.com/what-if-tool-resources/evil.keras?x=1",
        "https://storage.googleapis.com/what-if-tool-resources/evil.keras#frag",
        "file:///tmp/evil.h5",
    ]:
      with mock.patch.object(
          penguin_model.file_cache,
          "cached_path",
          side_effect=AssertionError("file_cache.cached_path should not run"),
      ):
        with self.assertRaisesRegex(ValueError, "Untrusted model URL"):
          penguin_model.PenguinModel(url)

  def test_blocks_h5_lambda_rce(self):
    tmp_dir = self.create_tempdir().full_path
    marker_path = os.path.join(tmp_dir, "lit_pwned_h5")
    ns = {}
    exec(  # pylint: disable=exec-used
        "fn = lambda x:"
        f" (__import__('pathlib').Path({marker_path!r}).write_text('pwned'),"
        " x)[1]",
        ns,
    )
    evil_model = penguin_model.keras.Sequential([
        penguin_model.keras.layers.Input(shape=(9,)),
        penguin_model.keras.layers.Lambda(ns["fn"]),
    ])
    evil_h5_path = os.path.join(tmp_dir, "evil.h5")
    evil_model.save(evil_h5_path)
    if os.path.exists(marker_path):
      os.remove(marker_path)
    disguised_h5_path = os.path.join(tmp_dir, "evil.bin")
    shutil.copyfile(evil_h5_path, disguised_h5_path)

    for model_path in [evil_h5_path, disguised_h5_path]:
      with self.assertRaisesRegex(
          ValueError, "Unsupported or unsafe model format"
      ):
        penguin_model.PenguinModel(model_path)
      self.assertFalse(os.path.exists(marker_path))

  def test_blocks_keras_v3_lambda_rce(self):
    tmp_dir = self.create_tempdir().full_path
    marker_path = os.path.join(tmp_dir, "lit_pwned_keras")
    ns = {}
    exec(  # pylint: disable=exec-used
        "fn = lambda x:"
        f" (__import__('pathlib').Path({marker_path!r}).write_text('pwned'),"
        " x)[1]",
        ns,
    )
    evil_model = penguin_model.keras.Sequential([
        penguin_model.keras.layers.Input(shape=(9,)),
        penguin_model.keras.layers.Lambda(ns["fn"]),
    ])
    evil_keras_path = os.path.join(tmp_dir, "evil.keras")
    evil_model.save(evil_keras_path)
    if os.path.exists(marker_path):
      os.remove(marker_path)

    with self.assertRaisesRegex(ValueError, "Lambda"):
      penguin_model.PenguinModel(evil_keras_path)
    self.assertFalse(os.path.exists(marker_path))

  def test_allows_safe_keras_v3_model(self):
    tmp_dir = self.create_tempdir().full_path
    good_model = penguin_model.keras.Sequential([
        penguin_model.keras.layers.Input(shape=(9,)),
        penguin_model.keras.layers.Dense(3, activation="softmax"),
    ])
    good_keras_path = os.path.join(tmp_dir, "good.keras")
    good_model.save(good_keras_path)

    model = penguin_model.PenguinModel(good_keras_path)
    preds = list(
        model.predict([{
            "body_mass_g": 4000,
            "culmen_depth_mm": 15,
            "culmen_length_mm": 50,
            "flipper_length_mm": 200,
            "island": "Biscoe",
            "sex": "Male",
        }])
    )
    self.assertLen(preds, 1)
    self.assertIn("predicted_species", preds[0])

  def test_allows_trusted_remote_url(self):
    tmp_dir = self.create_tempdir().full_path
    good_model = penguin_model.keras.Sequential([
        penguin_model.keras.layers.Input(shape=(9,)),
        penguin_model.keras.layers.Dense(3, activation="softmax"),
    ])
    good_keras_path = os.path.join(tmp_dir, "good.keras")
    good_model.save(good_keras_path)

    trusted_url = (
        "https://storage.googleapis.com/what-if-tool-resources/lit-models/"
        "penguin.h5"
    )
    with mock.patch.object(
        penguin_model.file_cache,
        "cached_path",
        return_value=good_keras_path,
    ) as mock_cached_path:
      model = penguin_model.PenguinModel(trusted_url)

    mock_cached_path.assert_called_once_with(trusted_url)
    self.assertIsNotNone(model.model)


if __name__ == "__main__":
  absltest.main()
