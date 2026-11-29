import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag.work_flow import (
    after_retrieve_kb,
    after_search_web,
    direct_answer,
    generate_from_both,
    route_after_supervisor,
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

    def test_direct_answer_uses_supervisor_reply_without_second_llm_call(self):
        state = {"answer": "Hello!", "trace": []}
        with patch("app.rag.work_flow.llm", side_effect=AssertionError("unexpected LLM call")), patch(
            "app.rag.work_flow.report_tool_progress"
        ):
            result = direct_answer(state)

        self.assertEqual(result["answer"], "Hello!")

    def test_supervisor_returns_direct_reply_in_its_route_result(self):
        response = SimpleNamespace(
            route="direct",
            standalone_question="Hello",
            direct_response="Hello there!",
        )
        router = SimpleNamespace(invoke=lambda prompt: response)
        model = SimpleNamespace(with_structured_output=lambda *args, **kwargs: router)
        state = {"question": "Hello", "history": [], "trace": []}

        with patch("app.rag.work_flow.llm", return_value=model), patch(
            "app.rag.work_flow.report_tool_progress"
        ):
            result = supervisor(state)

        self.assertEqual(result["route"], "direct")
        self.assertEqual(result["answer"], "Hello there!")

    def test_combined_answer_uses_and_cites_both_sources(self):
        model = SimpleNamespace(
            invoke=lambda prompt: SimpleNamespace(
                content="Combined answer"
                if "Private answer evidence" in prompt and "Web answer evidence" in prompt
                else ""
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
            "app.rag.work_flow.report_tool_progress"
        ):
            result = generate_from_both(state)

        self.assertEqual(result["answer"], "Combined answer")
        self.assertEqual(result["source_used"], "combined")
        self.assertEqual({citation["type"] for citation in result["citations"]}, {"web", "private_kb"})


if __name__ == "__main__":
    unittest.main()
