import json
import unittest

from fastapi.testclient import TestClient

from api import Pipeline, create_app


class Retriever:
    def search(self, question, top_k):
        return [{"chunk_id": "c", "doc_id": "bank", "page_number": 2, "text": "10"}]


class LLM:
    def tokenize(self, value):
        return list(value)

    def create_chat_completion(self, **kwargs):
        return {
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {"status": "answer", "answer": "10", "citations": ["S1"]}
                        )
                    }
                }
            ]
        }


class Fake(Pipeline):
    def initialize(self):
        self.retriever, self.llm = Retriever(), LLM()


class Missing(Pipeline):
    def initialize(self):
        pass


class ApiTests(unittest.TestCase):
    def test_api(self):
        with TestClient(create_app(Fake)) as client:
            self.assertEqual(client.get("/health").status_code, 200)
            self.assertEqual(client.get("/ready").status_code, 200)
            self.assertEqual(
                client.post("/search", json={"question": "x"}).json()["results"][0][
                    "page_number"
                ],
                2,
            )
            self.assertEqual(
                client.post("/answer", json={"question": "x"}).json()["citations"][0][
                    "doc_id"
                ],
                "bank",
            )
            self.assertEqual(
                client.post("/answer", json={"question": " "}).status_code, 422
            )
            self.assertEqual(
                client.post("/search", json={"question": "x", "top_k": 0}).status_code,
                422,
            )

    def test_missing(self):
        with TestClient(create_app(Missing)) as client:
            self.assertEqual(client.get("/ready").status_code, 503)
            self.assertEqual(
                client.post("/search", json={"question": "x"}).status_code, 503
            )
            self.assertEqual(
                client.post("/answer", json={"question": "x"}).status_code, 503
            )


class PipelineChecks(unittest.TestCase):
    def test_device_configuration(self):
        import os
        import sys
        from unittest.mock import MagicMock, patch

        import torch

        import rag_experiment as rag

        self.assertIsNotNone(torch)
        for device in ("cpu", "cuda"):
            with self.subTest(device=device):
                llama = MagicMock()
                llama.llama_supports_gpu_offload.return_value = True
                retriever = MagicMock()
                with (
                    patch.dict(os.environ, {"FINREPORT_DEVICE": device}),
                    patch.dict(sys.modules, {"llama_cpp": llama}),
                    patch("torch.cuda.is_available", return_value=True),
                    patch.object(rag, "load_corpus", return_value=([{}], "digest")),
                    patch.object(rag, "Retriever", retriever),
                    patch.object(rag, "model_files", return_value="model.gguf"),
                ):
                    Pipeline().initialize()
                self.assertEqual(retriever.call_args.kwargs["device"], device)
                self.assertEqual(
                    llama.Llama.call_args.kwargs["n_gpu_layers"],
                    0 if device == "cpu" else -1,
                )

    def test_existing_cache_is_loaded(self):
        import hashlib
        import tempfile
        from pathlib import Path
        from unittest.mock import MagicMock, patch

        import numpy as np
        import torch
        import transformers

        import rag_experiment as rag

        digest = "testdigest"
        key = (
            f"{digest}|{rag.MODELS['bge_m3']}|{rag.REVISIONS['bge_m3']}|"
            f"{torch.__version__}|{transformers.__version__}|v1"
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / (hashlib.sha256(key.encode()).hexdigest() + ".npy")
            np.save(path, np.array([[1.0, 0.0]], dtype=np.float32))
            model = MagicMock()
            model.to.return_value.eval.return_value = model
            with (
                patch.dict("os.environ", {"FINREPORT_MODEL_DIR": ""}),
                patch.object(transformers.AutoTokenizer, "from_pretrained"),
                patch.object(
                    transformers.AutoModel, "from_pretrained", return_value=model
                ),
            ):
                result = rag.Retriever(
                    [{"text": "x"}], digest, "bge_m3", device="cpu", cache_dir=directory
                )
            self.assertEqual(result.vectors.shape, (1, 2))

    def test_inference_error(self):
        class Broken(Fake):
            def answer(self, question):
                raise RuntimeError("failure")

        with TestClient(create_app(Broken), raise_server_exceptions=False) as client:
            self.assertEqual(
                client.post("/answer", json={"question": "x"}).status_code, 500
            )

    def test_llm_calls_are_serialized(self):
        import concurrent.futures
        import threading
        import time

        class TrackingLLM(LLM):
            active = 0
            maximum = 0
            lock = threading.Lock()

            def create_chat_completion(self, **kwargs):
                with self.lock:
                    self.active += 1
                    self.maximum = max(self.maximum, self.active)
                time.sleep(0.03)
                with self.lock:
                    self.active -= 1
                return super().create_chat_completion(**kwargs)

        pipeline = Fake()
        pipeline.initialize()
        pipeline.llm = TrackingLLM()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(pipeline.answer, ["x"] * 4))
        self.assertEqual(pipeline.llm.maximum, 1)
