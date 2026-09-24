"""OpenAI API server adapter for vLLM 0.29 and newer."""

import asyncio
import functools
import logging
from typing import Optional

import vllm
import vllm.envs as envs
from packaging.version import parse as parse_version
from vllm.entrypoints.launchers.api_server.app_state import init_app_state
from vllm.entrypoints.launchers.app import build_app
from vllm.entrypoints.launchers.cli_args import make_arg_parser
from vllm.entrypoints.launchers.launcher import (
    create_server_socket,
    create_server_unix_socket,
    serve_http,
    validate_api_server_args,
)
from vllm.entrypoints.serve.utils.api_utils import log_non_default_args
from vllm.reasoning import ReasoningParserManager
from vllm.tool_parsers import ToolParserManager
from vllm.utils.argparse_utils import FlexibleArgumentParser
from vllm.utils.network_utils import is_valid_ipv6_address
from vllm.utils.system_utils import set_ulimit
from vllm.version import __version__ as VLLM_VERSION

from trinity.common.models.vllm_patch import get_vllm_version


def setup_server_in_ray(args, logger):
    """Validate API arguments and bind the socket inside a Ray actor."""
    logger.info("vLLM API server version %s", VLLM_VERSION)
    log_non_default_args(args)

    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        ToolParserManager.import_tool_parser(args.tool_parser_plugin)
    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)

    validate_api_server_args(args)
    if args.uds:
        sock = create_server_unix_socket(args.uds)
        listen_address = f"unix:{args.uds}"
    else:
        sock_addr = (args.host or "", args.port)
        sock = create_server_socket(sock_addr, reuse_port=False)
        addr, port = sock_addr
        is_ssl = args.ssl_keyfile and args.ssl_certfile
        host_part = f"[{addr}]" if is_valid_ipv6_address(addr) else addr or "0.0.0.0"
        listen_address = f"http{'s' if is_ssl else ''}://{host_part}:{port}"
    set_ulimit()
    return listen_address, sock


def dummy_add_signal_handler(self, *args, **kwargs):
    """Ray owns process signals; the embedded server must not replace them."""


async def run_server_worker_in_ray(listen_address, sock, args, engine_client, logger):
    if args.tool_parser_plugin and len(args.tool_parser_plugin) > 3:
        ToolParserManager.import_tool_parser(args.tool_parser_plugin)
    if args.reasoning_parser_plugin and len(args.reasoning_parser_plugin) > 3:
        ReasoningParserManager.import_reasoning_parser(args.reasoning_parser_plugin)

    app = build_app(args)
    await init_app_state(engine_client, app.state, args)

    loop = asyncio.get_event_loop()
    loop.add_signal_handler = functools.partial(dummy_add_signal_handler, loop)
    logger.info("Starting embedded vLLM API server on %s", listen_address)

    shutdown_task = await serve_http(
        app,
        sock=sock,
        enable_ssl_refresh=args.enable_ssl_refresh,
        host=args.host,
        port=args.port,
        log_level=args.uvicorn_log_level,
        access_log=not args.disable_uvicorn_access_log,
        timeout_keep_alive=envs.VLLM_HTTP_TIMEOUT_KEEP_ALIVE,
        ssl_keyfile=args.ssl_keyfile,
        ssl_certfile=args.ssl_certfile,
        ssl_ca_certs=args.ssl_ca_certs,
        ssl_cert_reqs=args.ssl_cert_reqs,
        h11_max_incomplete_event_size=args.h11_max_incomplete_event_size,
        h11_max_header_count=args.h11_max_header_count,
    )
    try:
        await shutdown_task
    finally:
        sock.close()


async def run_api_server_in_ray_actor_v29(
    async_llm,
    host: str,
    port: int,
    model_path: str,
    logger: logging.Logger,
    enable_auto_tool_choice: bool = False,
    tool_call_parser: Optional[str] = None,
    reasoning_parser: Optional[str] = None,
    enable_log_requests: bool = False,
):
    if get_vllm_version() < parse_version("0.29.0"):
        raise ValueError(
            f"Unsupported vLLM version: {vllm.__version__}; expected 0.29.0 or newer"
        )

    parser = FlexibleArgumentParser(description="Run the embedded OpenAI API server.")
    parser = make_arg_parser(parser)
    cli_args = [
        "--host",
        str(host),
        "--port",
        str(port),
        "--model",
        model_path,
        "--enable-server-load-tracking",
    ]
    if enable_log_requests:
        cli_args.append("--enable-log-requests")
    if enable_auto_tool_choice:
        cli_args.append("--enable-auto-tool-choice")
    if tool_call_parser:
        cli_args.extend(["--tool-call-parser", tool_call_parser])
    if reasoning_parser:
        cli_args.extend(["--reasoning-parser", reasoning_parser])

    args = parser.parse_args(cli_args)
    args.structured_outputs_config.reasoning_parser = reasoning_parser or ""
    logger.info("Starting vLLM OpenAI API server with args: %s", args)
    listen_address, sock = setup_server_in_ray(args, logger)
    logger.info("vLLM API server listening on %s", listen_address)
    await run_server_worker_in_ray(listen_address, sock, args, async_llm, logger)
