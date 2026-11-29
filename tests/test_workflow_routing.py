import unittest
from types import SimpleNamespace
from unittest.mock import patch

from app.rag.work_flow import after_kb, after_web, generate_from_both, route_after_supervisor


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

    def test_combined_route_uses_both_only_when_both_sources_are_reliable(self):
        self.assertEqual(
            after_kb({"route": "both", "kb_grade": "weak"}),
            "search_web",
        )
        self.assertEqual(
            after_web({"route": "both", "kb_grade": "good", "web_grade": "good", "retry_count": 0}),
            "generate_from_both",
        )
        self.assertEqual(
            after_web({"route": "both", "kb_grade": "weak", "web_grade": "good", "retry_count": 0}),
            "generate_from_web",
        )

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
