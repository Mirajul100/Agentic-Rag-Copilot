import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag.work_flow import (
    after_retrieve_kb,
    after_search_web,
    direct_answer,
    generate_from_both,
    route_after_supervisor,
    stream_answer,
    supervisor,
)


class SupervisorRoutingTests(unittest.TestCase):
    def test_supervisor_selects_each_response_path(self):
        routes = {
            "kb": "retrieve_kb",
            "web": "search_web",
            "direct": "direct_answer",
            "both": "retrieve_kb",
        }
        for route, expected in routes.items():
            with self.subTest(route=route):
                self.assertEqual(route_after_supervisor({"route": route}), expected)

    def test_each_source_path_falls_back_without_extra_grader_calls(self):
        self.assertEqual(
            after_retrieve_kb({"route": "both", "kb_docs": []}),
            "search_web",
        )
        self.assertEqual(
            after_retrieve_kb({"route": "kb", "kb_docs": []}),
            "insufficient",
        )
        self.assertEqual(
            after_search_web({"route": "both", "kb_docs": [object()], "web_results": "web evidence"}),
            "generate_from_both",
        )
        self.assertEqual(
            after_search_web({"route": "both", "kb_docs": [], "web_results": "web evidence"}),
            "generate_from_web",
        )
        self.assertEqual(
            after_search_web({"route": "both", "kb_docs": [object()], "web_results": ""}),
            "generate_from_kb",
        )
        self.assertEqual(
            after_search_web({"route": "web", "kb_docs": [], "web_results": ""}),
            "insufficient",
        )

    def test_direct_answer_uses_code_formatting_prompt(self):
        code = "```python\nprint('Hello')\n```"
        with patch("app.rag.work_flow.stream_answer", return_value=code) as stream, patch(
            "app.rag.work_flow.report_tool_progress"
        ):
            state = {
                "question": "Write Python code that prints Hello",
                "history": [],
                "trace": [],
            }
            result = direct_answer(state)

        self.assertEqual(result["answer"], code)
        self.assertIn("fenced Markdown", stream.call_args.args[0])

    def test_stream_answer_emits_each_model_chunk(self):
        chunks = [SimpleNamespace(content="first "), SimpleNamespace(content="second")]
        model = SimpleNamespace(stream=lambda prompt: iter(chunks))
        events = []
        with patch("app.rag.work_flow.llm", return_value=model) as get_llm, patch(
            "app.rag.work_flow.get_stream_writer", return_value=events.append
        ):
            answer = stream_answer("prompt")

        self.assertEqual(answer, "first second")
        self.assertEqual(
            events,
            [
                {"type": "token", "content": "first "},
                {"type": "token", "content": "second"},
            ],
        )
        get_llm.assert_called_once_with(streaming=True)

    def test_supervisor_classifies_direct_request_without_generating_answer(self):
        response = SimpleNamespace(
            route="direct",
            standalone_question="Hello",
        )
        router = SimpleNamespace(invoke=lambda prompt: response)
        model = SimpleNamespace(with_structured_output=lambda *args, **kwargs: router)
        state = {"question": "Hello", "history": [], "trace": []}

        with patch("app.rag.work_flow.llm", return_value=model), patch(
            "app.rag.work_flow.report_tool_progress"
        ):
            result = supervisor(state)

        self.assertEqual(result["route"], "direct")
        self.assertNotIn("answer", result)

    def test_combined_answer_uses_and_cites_both_sources(self):
        model = SimpleNamespace(
            stream=lambda prompt: iter(
                [
                    SimpleNamespace(
                        content="Combined answer"
                        if "Private answer evidence" in prompt and "Web answer evidence" in prompt
                        else ""
                    )
                ]
            )
        )
        state = {
            "question": "Compare the policy with current public guidance",
            "current_query": "Compare the policy with current public guidance",
            "history": [],
            "kb_docs": [
                SimpleNamespace(
                    metadata={"source": "student-policy.pdf"},
                    page_content="Private answer evidence",
                )
            ],
            "web_results": "Web answer evidence",
            "citations": [{"title": "Public source", "type": "web", "url": "https://example.com"}],
            "trace": [],
        }

        with patch("app.rag.work_flow.llm", return_value=model), patch(
            "app.rag.work_flow.get_stream_writer", return_value=lambda event: None
        ), patch("app.rag.work_flow.report_tool_progress"):
            result = generate_from_both(state)

        self.assertEqual(result["answer"], "Combined answer")
        self.assertEqual(result["source_used"], "combined")
        self.assertEqual({citation["type"] for citation in result["citations"]}, {"web", "private_kb"})


if __name__ == "__main__":
    unittest.main()
