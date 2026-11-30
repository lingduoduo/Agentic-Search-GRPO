"""The vocabulary can be consumed without importing serving or ML code."""

import subprocess
import sys
import textwrap
from pathlib import Path


# Training code, and the serving web app (what was the servers/web package
# before the layout move).
_SERVING = (
    "src.training",
    "src.app",
    "src.internal.core.routing.intent",
    "src.internal.extension.observability.request_capture",
    "src.internal.task.run_driver_task",
    "src.internal.router",
    "src.internal.service.seeding_service",
    "src.internal.service.dataset_files_service",
    "src.internal.service.plain_chat_service",
    "src.internal.service.tool_agent_service",
    "src.internal.service.tool_approval_service",
    "src.internal.service.readiness_service",
    "src.internal.service.web_search_flow_service",
    "src.internal.handler.metrics_handler",
    "src.internal.handler.debug_handler",
    "src.internal.handler.datasets_handler",
    "src.internal.handler.ws_handler",
    "src.internal.schema.web_schema",
    "src.internal.schema.seeding_schema",
    "src.internal.schema.tool_agent_schema",
    "src.internal.schema.debug_schema",
    "src.internal.schema.datasets_schema",
)


def test_shared_intent_contracts_import_without_runtime_dependencies():
    source_root = str(Path(__file__).resolve().parents[2])
    script = textwrap.dedent(
        f"""
        import json
        import sys
        sys.path.insert(0, {source_root!r})

        class BlockRuntime:
            def find_spec(self, fullname, path=None, target=None):
                if (fullname.split('.')[0] in {{'torch', 'sentence_transformers'}}
                    or fullname.startswith({_SERVING!r})):
                    raise ImportError('runtime dependency: ' + fullname)
                return None

        sys.meta_path.insert(0, BlockRuntime())
        from src.config.intent import RouteStrategy
        assert json.dumps(RouteStrategy('search')) == '"search"'
        try:
            RouteStrategy('unknown')
        except ValueError:
            pass
        else:
            raise AssertionError('unsupported route was accepted')
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=20
    )
    assert completed.returncode == 0, completed.stderr
