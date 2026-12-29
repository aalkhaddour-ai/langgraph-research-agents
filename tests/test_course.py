"""Check the course API contract with simulated HTTP responses."""

import os
import unittest
from unittest.mock import Mock, patch

import requests

from gaia_agent.benchmark import course


class CourseTests(unittest.TestCase):
    """Verify downloads, validation and the exact payload sent for scoring."""

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_questions_preserve_order_and_optional_files(self, get):
        """The CLI and notebook select questions by their order on the server."""
        get.return_value.json.return_value = [
            {"task_id": "b", "question": "Read this", "Level": "1", "file_name": "b.py"},
            {"task_id": "a", "question": "How many?"},
        ]
        self.assertEqual(
            course.get_questions(),
            [course.Task("b", "Read this", "b.py"), course.Task("a", "How many?")],
        )
        get.assert_called_once_with(f"{course.API_URL}/questions", timeout=30)

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_bad_questions(self, get):
        """Reject ambiguous task IDs and unusable input before running the agent."""
        row = {"task_id": "a", "question": "How many?"}
        for data in (
            [], {}, [None], [{}], [row, row],
            [dict(row, question=" ")], [dict(row, file_name=1)],
        ):
            with self.subTest(data=data), self.assertRaises(ValueError):
                get.return_value.json.return_value = data
                course.get_questions()

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_reference_preserves_zero(self, get):
        """Ignore surrounding whitespace and keep zero as a valid answer."""
        get.return_value.text = (
            '{"task_id":"b","Question":"Other?","Final answer":"9"}\n'
            '{"task_id":"a","Question":" How many?","Final answer":" 0 "}\n'
        )
        self.assertEqual(course.get_reference_answer(course.Task("a", "How many? ")), "0")

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_reference_requires_both_id_and_question(self, get):
        """Neither an ID match nor a question match alone identifies a reference."""
        get.return_value.text = (
            '{"task_id":"a","Question":"Other?","Final answer":"7"}\n'
            '{"task_id":"b","Question":"How many?","Final answer":"9"}\n'
        )
        self.assertIsNone(course.get_reference_answer(course.Task("a", "How many?")))

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_empty_reference(self, get):
        """A blank reference means there is no answer to compare against."""
        get.return_value.text = '{"task_id":"a","Question":"How many?","Final answer":" "}'
        self.assertIsNone(course.get_reference_answer(course.Task("a", "How many?")))

    @patch("gaia_agent.benchmark.course.requests.get")
    def test_attachment(self, get):
        """Check both successful downloads and missing file contents."""
        task = course.Task("abc-123", "Read this", "abc-123.py")
        get.return_value.content = b"print(2)"
        self.assertEqual(course.get_file(task), b"print(2)")
        get.assert_called_once_with(f"{course.API_URL}/files/abc-123", timeout=60)
        get.return_value.content = b""
        with self.assertRaises(ValueError):
            course.get_file(task)
        get.return_value.raise_for_status.side_effect = requests.HTTPError("404")
        with self.assertRaises(requests.HTTPError):
            course.get_file(task)

    @patch.dict(os.environ, HF_TOKEN="test-token")
    @patch("gaia_agent.benchmark.course.requests.get")
    def test_missing_course_file_uses_token_only_on_hub(self, get):
        """The fallback request goes directly to the gated dataset."""
        # The course returns 404 first. The Hub then serves the attachment.
        get.side_effect = [Mock(status_code=404), Mock(content=b"data", ok=True)]
        task = course.Task("abc", "Read this", "abc.png")
        self.assertEqual(course.get_file(task), b"data")
        self.assertNotIn("headers", get.call_args_list[0].kwargs)
        get.assert_called_with(
            f"{course.VALIDATION_URL}/abc.png",
            headers={"Authorization": "Bearer test-token"},
            timeout=60,
        )

    @patch.dict(os.environ, HF_TOKEN="")
    @patch("gaia_agent.benchmark.course.requests.get")
    def test_missing_course_file_without_token(self, get):
        """Explain the setup step when the fallback needs credentials."""
        get.return_value.status_code = 404
        with self.assertRaisesRegex(ValueError, "HF_TOKEN"):
            course.get_file(course.Task("abc", "Read this", "abc.png"))
        self.assertEqual(get.call_count, 1)

    @patch.dict(os.environ, HF_TOKEN="test-token")
    @patch("gaia_agent.benchmark.course.requests.get")
    def test_denied_validation_file_explains_both_requests(self, get):
        """Explain the account and token checks without echoing private server details."""
        for status in (401, 403):
            denied = Mock(status_code=status, url=course.VALIDATION_URL, text="hidden details")
            get.side_effect = [Mock(status_code=404), denied]
            with self.subTest(status=status), self.assertRaises(ValueError) as error:
                course.get_file(course.Task("abc", "Inspect", "abc.png"))
            message = str(error.exception)
            for detail in ("404", str(status), course.DATASET_URL, "HF_TOKEN", "read permission"):
                self.assertIn(detail, message)
            self.assertNotIn("test-token", message)
            self.assertNotIn("hidden details", message)

    @patch.dict(os.environ, HF_TOKEN="test-token")
    @patch("gaia_agent.benchmark.course.requests.get")
    def test_signed_download_errors_are_private(self, get):
        """A storage rejection or connection error need not indicate a missing grant."""
        signed = "https://storage.example/file?sig=private"
        for failure in (Mock(status_code=403, url=signed), requests.Timeout(signed)):
            get.side_effect = [Mock(status_code=404), failure]
            with self.assertRaisesRegex(ValueError, "storage") as error:
                course.get_file(course.Task("abc", "Inspect", "abc.png"))
            self.assertNotIn("private", str(error.exception))
            self.assertNotIn("HF_TOKEN", str(error.exception))

    @patch.dict(os.environ, HF_TOKEN="test-token")
    @patch("gaia_agent.benchmark.course.requests.get")
    def test_course_access_denial_does_not_trigger_fallback(self, get):
        """Only a public course 404 permits trying the gated validation URL."""
        get.return_value.status_code = 403
        get.return_value.raise_for_status.side_effect = requests.HTTPError("403")
        with self.assertRaises(requests.HTTPError):
            course.get_file(course.Task("abc", "Inspect", "abc.png"))
        get.assert_called_once_with(f"{course.API_URL}/files/abc", timeout=60)

    @patch("gaia_agent.benchmark.course.requests.post")
    def test_submission_format_and_zero_score(self, post):
        """Both a numeric answer of zero and a zero score are valid."""
        result = {"score": 0.0, "total_attempted": 1, "correct_count": 0}
        post.return_value.json.return_value = result
        self.assertEqual(course.submit_answers("user", "org/agent", {"a": " 0 "}), result)
        post.assert_called_once_with(
            f"{course.API_URL}/submit",
            json={
                "username": "user",
                "agent_code": "https://huggingface.co/spaces/org/agent/tree/main",
                "answers": [{"task_id": "a", "submitted_answer": "0"}],
            },
            timeout=60,
        )

    @patch("gaia_agent.benchmark.course.requests.post")
    def test_invalid_submissions_never_sent(self, post):
        """A missing identity, code link or answer must stop the POST."""
        for args in (
            (" ", "org/agent", {"a": "1"}),
            ("user", "agent", {"a": "1"}),
            ("user", "org/agent", {}),
            ("user", "org/agent", {"a": "1", "b": " "}),
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                course.submit_answers(*args)
        post.assert_not_called()

    @patch("gaia_agent.benchmark.course.requests.post")
    def test_invalid_score(self, post):
        """Require a numeric percentage before reporting success."""
        for data in ([], {}, {"score": True}, {"score": 101}):
            with self.subTest(data=data), self.assertRaises(ValueError):
                post.return_value.json.return_value = data
                course.submit_answers("user", "org/agent", {"a": "1"})
