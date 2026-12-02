"""🐧 TensorFlow Keras model for the Penguin dataset."""

import os
import posixpath
from urllib import parse as urllib_parse
import zipfile

from lit_nlp.api import model as lit_model
from lit_nlp.api import types as lit_types
from lit_nlp.examples.penguin import data as penguin_data
from lit_nlp.lib import file_cache
import numpy as np
import tf_keras as keras

os.environ['TF_USE_LEGACY_KERAS'] = '1'

_VOCABS = penguin_data.VOCABS
_TRUSTED_URL_HOST = 'storage.googleapis.com'
_TRUSTED_URL_PATH_PREFIX = '/what-if-tool-resources/'


def _is_trusted_remote_url(path: str) -> bool:
  """Returns True if `path` is an HTTPS URL under the trusted GCS prefix."""
  parsed = urllib_parse.urlparse(path.strip())
  if parsed.scheme.lower() != 'https':
    return False
  if parsed.username or parsed.password or parsed.port is not None:
    return False
  if parsed.params or parsed.query or parsed.fragment:
    return False
  if (parsed.hostname or '').lower() != _TRUSTED_URL_HOST:
    return False
  unquoted_path = urllib_parse.unquote(parsed.path)
  if '\\' in unquoted_path or '?' in unquoted_path or '#' in unquoted_path:
    return False
  if '..' in unquoted_path.split('/'):
    return False
  normalized_path = posixpath.normpath(unquoted_path)
  return normalized_path.startswith(_TRUSTED_URL_PATH_PREFIX)


def _validate_model_path(path: str) -> bool:
  """Validates `path` and returns True if it is a trusted remote URL."""
  parsed = urllib_parse.urlparse(path.strip())
  if parsed.scheme:
    if not _is_trusted_remote_url(path):
      raise ValueError(
          f'Untrusted model URL: {path!r}. Only HTTPS URLs under '
          f'https://{_TRUSTED_URL_HOST}{_TRUSTED_URL_PATH_PREFIX} are '
          'allowed.'
      )
    return True
  return False


class PenguinModel(lit_model.BatchedModel):
  """TensorFlow Keras model for penguin classification."""

  def __init__(self, path: str):
    is_trusted_url = _validate_model_path(path)
    local_path = file_cache.cached_path(path)
    is_keras_v3 = (
        os.path.isfile(local_path)
        and local_path.endswith('.keras')
        and zipfile.is_zipfile(local_path)
    )
    is_saved_model = os.path.isdir(local_path)
    if not (is_keras_v3 or is_saved_model or is_trusted_url):
      raise ValueError(
          f'Unsupported or unsafe model format at {path!r}. Legacy HDF5 '
          '(.h5) models are rejected unless loaded from a trusted URL; use '
          "'.keras' or SavedModel format instead."
      )
    with keras.saving.serialization_lib.SafeModeScope(safe_mode=True):
      self.model = keras.models.load_model(
          local_path, compile=False, safe_mode=True
      )
    # Feature column means and variance to normalize values before
    # prediction.
    self.means = np.array([
        4.23795547e+03, 1.71222672e+01, 4.40004048e+01, 2.01587045e+02,
        5.14170040e-01, 3.40080972e-01, 1.45748988e-01, 4.89878543e-01,
        5.10121457e-01
    ])
    self.vars = np.array([
        6.29523451e+05, 4.17662973e+00, 2.76167220e+01, 1.97108820e+02,
        2.49799210e-01, 2.24425904e-01, 1.24506220e-01, 2.49897556e-01,
        2.49897556e-01
    ])

  def max_minibatch_size(self) -> int:
    return 32

  def predict_minibatch(self, inputs):

    def convert_input(inp):
      ex = np.array([
          inp['body_mass_g'], inp['culmen_depth_mm'], inp['culmen_length_mm'],
          inp['flipper_length_mm'], 0, 0, 0, 0, 0
      ])
      # Set one-hot encodings of categorical features.
      island_index = _VOCABS['island'].index(inp['island'])
      sex_index = _VOCABS['sex'].index(inp['sex'])
      # Island one-hot encodings start at input index 4.
      ex[island_index + 4] = 1
      # Sex one-hot encodings start at input index 7.
      ex[sex_index + 7] = 1

      # Normalize feature values.
      ex = (ex - self.means) / (self.vars**0.5)
      return ex.tolist()

    adjusted_inputs = [convert_input(inp) for inp in inputs]
    model_output = self.model.predict(adjusted_inputs)

    ret = [{'predicted_species': out} for out in model_output]
    return ret

  @classmethod
  def init_spec(cls) -> lit_types.Spec:

    default_model_path = ('https://storage.googleapis.com/'
                          'what-if-tool-resources/lit-models/penguin.h5')
    return {'path': lit_types.String(default=default_model_path)}

  def input_spec(self) -> lit_types.Spec:
    return penguin_data.INPUT_SPEC

  def output_spec(self) -> lit_types.Spec:
    return {
        'predicted_species': lit_types.MulticlassPreds(
            parent='species', vocab=_VOCABS['species']
        )
    }
