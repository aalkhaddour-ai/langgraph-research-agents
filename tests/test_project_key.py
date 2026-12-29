"""Verify credential selection with synthetic values and no network or private files."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from pydantic import SecretStr

from gaia_agent import config


class ProjectKeyTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"OPENAI_API_KEY": "stale-test-value"}, clear=True))
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.fixture = root / "synthetic.conf"
        self.enterContext(patch.object(config, "ENV_FILE", self.fixture))

    def test_next_client_picks_up_a_rotation_without_replacing_the_shell_key(self):
        """Exercise the actual SDK client twice with a mock HTTP transport."""
        def reply(request):
            self.assertEqual(request.url.host, "api.openai.com")
            self.assertEqual(request.headers["authorization"], "Bearer " + current)
            return httpx.Response(200, json={"object": "list", "data": []})

        for current in ("first-test-key", "second-test-key"):
            self.fixture.write_text(f"OPENAI_API_KEY={current}\nHF_TOKEN=test-token\n")
            key = config.project_key(load_settings=True)
            self.assertNotIn(current, repr(key))
            http = httpx.Client(transport=httpx.MockTransport(reply))
            with config.create_client(http_client=http, key=key) as client:
                client.models.list()
            self.assertEqual(os.getenv("OPENAI_API_KEY"), "stale-test-value")
            self.assertEqual(os.getenv("HF_TOKEN"), "test-token")

    def test_key_only_mode_does_not_import_other_settings(self):
        self.fixture.write_text("OPENAI_API_KEY=test-key\nHF_TOKEN=ignored\n")
        self.assertIsNotNone(config.project_key())
        self.assertNotIn("HF_TOKEN", os.environ)
        self.fixture.write_text("OPENAI_API_KEY=\n")
        self.assertIsNone(config.project_key())

    def test_custom_endpoint_cannot_receive_the_selected_project_credential(self):
        self.fixture.write_text("OPENAI_API_KEY=test-key\nOPENAI_BASE_URL=https://custom.invalid/v1\n")
        self.assertIsNone(config.project_key(load_settings=True))
        with self.assertRaisesRegex(ValueError, "No project key"):
            config.batch_key("project", official_only=True)
        self.assertNotIn("OPENAI_BASE_URL", os.environ)
        self.assertEqual(os.getenv("OPENAI_API_KEY"), "stale-test-value")

    def test_batch_selects_a_fresh_key_without_exporting_it(self):
        self.fixture.write_text('OPENAI_API_KEY=" fresh-test-key "\nHF_TOKEN=ignored\n')
        self.assertEqual(config.batch_key(), SecretStr("fresh-test-key"))
        self.assertNotIn("HF_TOKEN", os.environ)
        self.assertEqual(config.batch_key("process"), SecretStr("stale-test-value"))
        self.fixture.write_text("OPENAI_API_KEY=rotated-test-key\n")
        self.assertEqual(config.batch_key(), SecretStr("rotated-test-key"))
        self.assertEqual(os.getenv("OPENAI_API_KEY"), "stale-test-value")

    def test_custom_process_endpoint_is_rejected_by_matched_runner(self):
        with patch.dict(os.environ, OPENAI_BASE_URL="https://custom.invalid/v1"), \
                patch.object(config, "dotenv_values") as read:
            with self.assertRaisesRegex(ValueError, "standard OpenAI endpoint"):
                config.batch_key(official_only=True)
            self.assertIsNone(config.batch_key())
            read.assert_not_called()

    def test_only_explicit_shell_preference_overrides_local_settings(self):
        self.fixture.write_text("OPENAI_API_KEY=test-key\n")
        self.assertEqual(config.load_config(), SecretStr("test-key"))
        self.assertIsNone(config.load_config(prefer_project_key=False))
        del os.environ["OPENAI_API_KEY"]
        self.assertEqual(config.load_config(prefer_project_key=False), SecretStr("test-key"))
        self.assertNotIn("OPENAI_API_KEY", os.environ)
        with self.assertRaisesRegex(ValueError, "OPENAI_API_KEY"):
            config.batch_key("process")

    def test_default_clients_and_direct_agents_ignore_a_stale_export(self):
        from gaia_agent import BasicAgent, CodeAgent, LLMAgent

        for i, agent in enumerate((BasicAgent, LLMAgent, CodeAgent)):
            with self.subTest(agent=agent.__name__):
                selected = f"synthetic-key-{i}"
                self.fixture.write_text(f"OPENAI_API_KEY={selected}\nHF_TOKEN=ignored\n")

                def respond(request):
                    self.assertEqual(request.headers["authorization"], "Bearer " + selected)
                    return httpx.Response(200, json={"object": "list", "data": []})

                http = httpx.Client(transport=httpx.MockTransport(respond))
                with patch.object(config, "DefaultHttpxClient", return_value=http), agent().client as client:
                    client.models.list()
                self.assertEqual(os.getenv("OPENAI_API_KEY"), "stale-test-value")
                self.assertNotIn("HF_TOKEN", os.environ)

    def test_pinned_or_custom_clients_do_not_load_project_credentials(self):
        with patch.object(config, "dotenv_values", side_effect=AssertionError):
            with config.create_client(key=None) as client:
                self.assertEqual(client.api_key, "stale-test-value")
            with config.create_client(key=SecretStr("pinned-test-key")) as client:
                self.assertEqual(client.api_key, "pinned-test-key")
            with patch.dict(os.environ, OPENAI_BASE_URL="https://custom.invalid/v1"), config.create_client() as client:
                self.assertEqual(client.api_key, "stale-test-value")
                self.assertEqual(client.base_url.host, "custom.invalid")

    def test_disabled_and_hosted_settings_skip_the_loader(self):
        for setting in ({"SPACE_ID": "test-space"}, {"PYTHON_DOTENV_DISABLED": "true"}):
            with patch.dict(os.environ, setting), patch.object(config, "dotenv_values") as read:
                self.assertIsNone(config.project_key(load_settings=True))
                self.assertEqual(config.batch_key(), SecretStr("stale-test-value"))
                read.assert_not_called()

    def test_brave_is_selected_separately_and_never_exported_from_project_settings(self):
        self.fixture.write_text("GAIA_SEARCH_PROVIDER=brave\nBRAVE_SEARCH_API_KEY=search-only\n")
        self.assertIsNone(config.project_key(load_settings=True))
        self.assertEqual(os.getenv("GAIA_SEARCH_PROVIDER"), "brave")
        self.assertNotIn("BRAVE_SEARCH_API_KEY", os.environ)
        self.assertEqual(config.brave_key("project"), SecretStr("search-only"))
        with patch.object(config, "dotenv_values") as read:
            with self.assertRaisesRegex(ValueError, "BRAVE_SEARCH_API_KEY"):
                config.brave_key("process")
            os.environ["BRAVE_SEARCH_API_KEY"] = "shell-only"
            self.assertEqual(config.brave_key("process"), SecretStr("shell-only"))
            read.assert_not_called()
        self.assertEqual(config.brave_key(), SecretStr("search-only"))
        self.fixture.write_text("")
        with self.assertRaisesRegex(ValueError, "BRAVE_SEARCH_API_KEY"):
            config.brave_key("project")
