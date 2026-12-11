import os
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, Mock, patch


DEMO = Path(__file__).resolve().with_name("web_demo_gradio.py")


class CheckpointLoadingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(directory.name)

        self.transformers = MagicMock()
        self.transformers.PreTrainedModel = type("PreTrainedModel", (), {})
        self.transformers.PreTrainedTokenizer = type("PreTrainedTokenizer", (), {})
        self.transformers.PreTrainedTokenizerFast = type("PreTrainedTokenizerFast", (), {})
        self.transformers.StoppingCriteria = type("StoppingCriteria", (), {})
        self.peft = MagicMock()
        self.peft.PeftModelForCausalLM = type("PeftModelForCausalLM", (), {})
        for patcher in (
            patch.dict(sys.modules, {
                "gradio": MagicMock(),
                "torch": Mock(),
                "transformers": self.transformers,
                "peft": self.peft,
            }),
            patch.dict(os.environ),
            patch("socket.gethostbyname", return_value="127.0.0.1"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        os.environ.pop("MODEL_PATH", None)
        os.environ.pop("TOKENIZER_PATH", None)

    def test_defaults_to_hub_id_without_a_local_checkpoint(self):
        runpy.run_path(str(DEMO))

        self.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            "THUDM/chatglm3-6b", trust_remote_code=True, device_map="auto"
        )
        self.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            "THUDM/chatglm3-6b", trust_remote_code=True
        )

    def test_prefers_the_existing_default_local_checkpoint(self):
        checkpoint = Path("chatglm3-6b")
        checkpoint.mkdir()
        runpy.run_path(str(DEMO))

        self.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            checkpoint.resolve(), trust_remote_code=True, device_map="auto"
        )
        self.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            checkpoint.resolve(), trust_remote_code=True
        )

    def test_uses_configured_model_and_tokenizer(self):
        Path("chatglm3-6b").mkdir()
        os.environ["MODEL_PATH"] = "THUDM/chatglm3-6b-32k"
        tokenizer = Path("tokenizer")
        tokenizer.mkdir()
        os.environ["TOKENIZER_PATH"] = str(tokenizer)
        runpy.run_path(str(DEMO))

        self.transformers.AutoModelForCausalLM.from_pretrained.assert_called_once_with(
            os.environ["MODEL_PATH"], trust_remote_code=True, device_map="auto"
        )
        self.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            tokenizer.resolve(), trust_remote_code=True
        )

    def test_local_adapter_defaults_to_base_model_tokenizer(self):
        checkpoint = Path("adapter")
        checkpoint.mkdir()
        (checkpoint / "adapter_config.json").touch()
        os.environ["MODEL_PATH"] = str(checkpoint)
        adapter = self.peft.AutoPeftModelForCausalLM.from_pretrained.return_value
        adapter.peft_config = {
            "default": Mock(base_model_name_or_path="THUDM/chatglm3-6b"),
        }
        runpy.run_path(str(DEMO))

        self.peft.AutoPeftModelForCausalLM.from_pretrained.assert_called_once_with(
            checkpoint.resolve(), trust_remote_code=True, device_map="auto"
        )
        self.transformers.AutoTokenizer.from_pretrained.assert_called_once_with(
            "THUDM/chatglm3-6b", trust_remote_code=True
        )
