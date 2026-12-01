# Copyright 2026 Google LLC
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
# ==============================================================================

import io
import json
from typing import Optional
from unittest import mock

from absl.testing import absltest
from lit_nlp import app as lit_app
from lit_nlp.api import dataset as lit_dataset
from lit_nlp.api import types as lit_types
from lit_nlp.lib import testing_utils


class _TestDataset(lit_dataset.Dataset):

  def __init__(self, val: float = 1.0):
    self._examples = [{'val': val}]

  def spec(self) -> lit_types.Spec:
    return {'val': lit_types.Scalar()}

  def init_spec(self) -> lit_types.Spec:
    return {'val': lit_types.Scalar(required=False)}


class AppTest(absltest.TestCase):

  def _make_app(self, demo_mode: bool) -> lit_app.LitApp:
    test_model = testing_utils.IdentityRegressionModelForTesting()
    return lit_app.LitApp(
        models={'test_model': test_model},
        datasets={'test_ds': _TestDataset()},
        generators={},
        interpreters={},
        metrics={},
        client_root=self.create_tempdir().full_path,
        demo_mode=demo_mode,
    )

  def test_create_dataset_blocked_in_demo_mode(self):
    app = self._make_app(demo_mode=True)
    result = app._create_dataset(
        data={'config': {'new_name': 'new_ds', 'val': 2.0}},
        dataset_name='test_ds',
    )
    self.assertIsNone(result)
    self.assertNotIn('new_ds', app._datasets)

  def test_create_dataset_succeeds_when_not_demo_mode(self):
    app = self._make_app(demo_mode=False)
    result = app._create_dataset(
        data={'config': {'new_name': 'new_ds', 'val': 2.0}},
        dataset_name='test_ds',
    )
    self.assertIsNotNone(result)
    _, new_name = result
    self.assertEqual(new_name, 'new_ds')
    self.assertIn('new_ds', app._datasets)

  def test_create_model_blocked_in_demo_mode(self):
    app = self._make_app(demo_mode=True)
    result = app._create_model(
        data={'config': {'new_name': 'new_model'}},
        model_name='test_model',
    )
    self.assertIsNone(result)
    self.assertNotIn('new_model', app._models)

  def test_create_model_succeeds_when_not_demo_mode(self):
    app = self._make_app(demo_mode=False)
    result = app._create_model(
        data={'config': {'new_name': 'new_model'}},
        model_name='test_model',
    )
    self.assertIsNotNone(result)
    _, new_names = result
    self.assertEqual(new_names, ['new_model'])
    self.assertIn('new_model', app._models)

  def _call_wsgi(
      self,
      app: lit_app.LitApp,
      path: str,
      method: str = 'POST',
      query_string: str = '',
      body: bytes = b'',
      content_type: str = '',
      headers: Optional[dict[str, str]] = None,
  ) -> tuple[int, dict[str, str], bytes]:
    environ = {
        'REQUEST_METHOD': method,
        'PATH_INFO': path,
        'QUERY_STRING': query_string,
        'SERVER_NAME': '127.0.0.1',
        'SERVER_PORT': '5432',
        'HTTP_HOST': '127.0.0.1:5432',
        'wsgi.url_scheme': 'http',
        'wsgi.input': io.BytesIO(body),
        'CONTENT_LENGTH': str(len(body)),
    }
    if content_type:
      environ['CONTENT_TYPE'] = content_type
    for k, v in (headers or {}).items():
      environ['HTTP_' + k.upper().replace('-', '_')] = v

    captured_status = 0
    captured_headers: dict[str, str] = {}

    def start_response(status, response_headers, unused_exc_info=None):
      nonlocal captured_status, captured_headers
      captured_status = int(status.split(' ', 1)[0])
      captured_headers = {str(k): str(v) for k, v in response_headers}

    body_iter = app(environ, start_response)
    resp_body = b''.join(body_iter)
    return captured_status, captured_headers, resp_body

  def test_make_handler_blocks_csrf_and_requires_json(self):
    app = self._make_app(demo_mode=False)
    payload = json.dumps({'config': {'new_name': 'pwn_model'}}).encode('utf-8')

    status, _, _ = self._call_wsgi(
        app,
        '/create_model',
        method='POST',
        query_string='model_name=test_model',
        body=payload,
        content_type='text/plain;charset=UTF-8',
        headers={
            'Origin': 'http://attacker.example',
            'Sec-Fetch-Site': 'cross-site',
        },
    )
    self.assertEqual(status, 403)
    self.assertNotIn('pwn_model', app._models)

    status, _, _ = self._call_wsgi(
        app,
        '/create_model',
        method='POST',
        query_string='model_name=test_model',
        body=payload,
        content_type='text/plain',
    )
    self.assertEqual(status, 415)
    self.assertNotIn('pwn_model', app._models)

    ds_payload = json.dumps(
        {'config': {'new_name': 'pwn_ds', 'val': 2.0}}
    ).encode('utf-8')
    status, _, _ = self._call_wsgi(
        app,
        '/create_dataset',
        method='POST',
        query_string='dataset_name=test_ds',
        body=ds_payload,
        content_type='application/x-www-form-urlencoded',
    )
    self.assertEqual(status, 415)
    self.assertNotIn('pwn_ds', app._datasets)

  def test_make_handler_blocks_cross_origin_even_with_json(self):
    app = self._make_app(demo_mode=False)
    payload = json.dumps({'config': {'new_name': 'pwn_model'}}).encode('utf-8')

    for headers in [
        {'Origin': 'http://attacker.example', 'Sec-Fetch-Site': 'cross-site'},
        {'Origin': 'http://127.0.0.1:8000', 'Sec-Fetch-Site': 'same-site'},
        {'Origin': 'http://attacker.example'},
        {'Origin': 'null'},
        {'Sec-Fetch-Site': 'none'},
    ]:
      status, _, _ = self._call_wsgi(
          app,
          '/create_model',
          method='POST',
          query_string='model_name=test_model',
          body=payload,
          content_type='application/json',
          headers=headers,
      )
      self.assertEqual(status, 403)
      self.assertNotIn('pwn_model', app._models)

  def test_make_handler_blocks_non_post_and_preflight(self):
    app = self._make_app(demo_mode=False)

    status, _, _ = self._call_wsgi(
        app,
        '/create_model',
        method='GET',
        query_string='model_name=test_model',
    )
    self.assertEqual(status, 405)

    status, resp_headers, _ = self._call_wsgi(
        app,
        '/create_model',
        method='OPTIONS',
        query_string='model_name=test_model',
        headers={
            'Origin': 'http://attacker.example',
            'Access-Control-Request-Method': 'POST',
            'Access-Control-Request-Headers': 'content-type',
            'Sec-Fetch-Site': 'cross-site',
        },
    )
    self.assertEqual(status, 405)
    self.assertNotIn('Access-Control-Allow-Origin', resp_headers)

  def test_make_handler_allows_same_origin_and_programmatic_json(self):
    app = self._make_app(demo_mode=False)

    status, _, _ = self._call_wsgi(
        app,
        '/create_model',
        method='POST',
        query_string='model_name=test_model',
        body=json.dumps({'config': {'new_name': 'same_origin_model'}}).encode(
            'utf-8'
        ),
        content_type='application/json; charset=utf-8',
        headers={
            'Origin': 'http://127.0.0.1:5432',
            'Sec-Fetch-Site': 'same-origin',
        },
    )
    self.assertEqual(status, 200)
    self.assertIn('same_origin_model', app._models)

    status, _, _ = self._call_wsgi(
        app,
        '/create_model',
        method='POST',
        query_string='model_name=test_model',
        body=json.dumps({'config': {'new_name': 'remote_model'}}).encode(
            'utf-8'
        ),
        content_type='application/json',
    )
    self.assertEqual(status, 200)
    self.assertIn('remote_model', app._models)

    status, _, _ = self._call_wsgi(
        app,
        '/get_info',
        method='POST',
        body=b'{}',
        content_type='application/json',
        headers={
            'Origin': 'https://colab-proxy.googleusercontent.com',
            'Sec-Fetch-Site': 'same-origin',
        },
    )
    self.assertEqual(status, 200)


if __name__ == '__main__':
  absltest.main()
