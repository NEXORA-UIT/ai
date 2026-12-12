"""Entrypoints must run without any local model package or cloud credentials."""

import subprocess
import sys
import tomllib
from pathlib import Path


def test_dependencies_do_not_install_local_models():
    config = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    dependencies = config["project"]["dependencies"]
    for package in ("torch", "sentence-transformers", "tokenizers"):
        assert not any(dep.startswith(package) for dep in dependencies)
    assert "pytorch-cpu" not in repr(config.get("tool", {}).get("uv", {}))


def test_entrypoints_and_protocol_never_import_local_models_or_call_cloud():
    program = """
import importlib.abc,sys,os
class BlockLocal(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        blocked={'torch','sentence_transformers','tokenizers',
                 'transformers','huggingface_hub'}
        if fullname.split('.')[0] in blocked:
            raise AssertionError('Local model dependency imported: '+fullname)
sys.meta_path.insert(0,BlockLocal())
os.environ.pop('GEMINI_API_KEY',None)
os.environ['AI_WARMUP_MODELS']='0'
from google import genai
def no_client(*a,**k):
    raise AssertionError('Unexpected cloud client')
genai.Client=no_client
from src.embedding import Embedder, GeminiEmbedder
from src.ingestion.chunking.tokenizer import TiktokenTokenCounter
import scripts.ingestion.preview
import scripts.db.reindex_board
import evaluation.seed_corpus
import evaluation.run_retrieval_cli
from fastapi.testclient import TestClient
from src.main import app
with TestClient(app) as client:
    assert client.get('/health').json()=={'status':'ok'}
print('imports-and-health-ok')
"""
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == 0, result.stderr
    assert "imports-and-health-ok" in result.stdout


def test_preview_uses_cloud_flags_and_tiktoken_defaults():
    from scripts.ingestion.preview import _build_parser

    parser = _build_parser()
    help_text = parser.format_help()
    assert "--device" not in help_text
    assert "Gemini" in help_text
    assert "cl100k_base" in help_text


def test_chunk_preview_reports_the_actual_tokenizer(tmp_path, capsys):
    from scripts.ingestion.preview import main

    source = tmp_path / "preview.txt"
    source.write_text("Nexora knowledge base preview.", encoding="utf-8")
    assert main(["--file", str(source), "--chunk"]) == 0
    output = capsys.readouterr().out
    assert "cl100k_base" in output
    assert "BGE-M3" not in output
