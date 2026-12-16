import json
import unittest

from rag_experiment import numeric_values, prompt_for, score_answer, validate_response


class RagTests(unittest.TestCase):
    def setUp(self):
        self.contexts = [
            {
                "doc_id": "bank_2024_annual",
                "page_number": 4,
                "text": "Прибыль 12,5 млн рублей.",
            }
        ]

    def test_prompt_contains_only_question_and_retrieved_context(self):
        prompt = prompt_for("Какова прибыль?", self.contexts)
        self.assertIn("[S1]", prompt)
        self.assertIn("страница PDF: 4", prompt)
        self.assertNotIn("gold_answer", prompt)
        self.assertNotIn("gold_evidence", prompt)

    def test_citations_checked_against_context(self):
        result = validate_response(
            json.dumps({"status": "answer", "answer": "12,5 млн", "citations": ["S1"]}),
            self.contexts,
        )
        self.assertEqual(result["status"], "answer")
        self.assertEqual(result["citations"][0]["page_number"], 4)
        for raw in (
            "not json",
            json.dumps({"status": "answer", "answer": "12", "citations": ["S2"]}),
            json.dumps({"status": "answer", "answer": "12", "citations": []}),
        ):
            with self.subTest(raw=raw):
                self.assertEqual(
                    validate_response(raw, self.contexts)["status"], "refuse"
                )

    def test_numeric_proxy_and_refusal_penalty(self):
        self.assertEqual(numeric_values("−12,5 и 20"), {"-12.5", "2E+1"})
        label = {
            "gold_answer": "12,5 млн",
            "gold_evidence": [{"doc_id": "bank_2024_annual", "pages": [4]}],
        }
        answer = validate_response(
            json.dumps({"status": "answer", "answer": "12.5 млн", "citations": ["S1"]}),
            self.contexts,
        )
        self.assertEqual(
            score_answer(answer, label)["numeric_all_gold_values_present_proxy"], 1
        )
        refusal = validate_response(
            json.dumps({"status": "refuse", "answer": "", "citations": []}),
            self.contexts,
        )
        self.assertEqual(
            score_answer(refusal, label)["numeric_all_gold_values_present_proxy"], 0
        )


if __name__ == "__main__":
    unittest.main()
