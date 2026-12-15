# Copyright The Lightning AI team.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import argparse
from argparse import Namespace, _SubParsersAction

from litdata.cli import LitFormatter


def _run_clear_cache(args: Namespace) -> None:
    from litdata.cli.handler.cache import clear_cache

    clear_cache(args)


def _run_show_cache_path(args: Namespace) -> None:
    from litdata.cli.handler.cache import show_cache_path

    show_cache_path(args)


def _run_optimize_dataset(args: Namespace) -> None:
    from litdata.cli.handler.optimize import optimize_dataset

    optimize_dataset(args)


def register_cache_subcommand(subparser: _SubParsersAction) -> None:
    """Add the cache subcommand to the main parser."""
    cache_parser = subparser.add_parser("cache", help="Cache related commands.", formatter_class=LitFormatter)
    cache_parser.description = (
        "Cache related commands for managing the default cache used by StreamingDataset and other utilities."
    )

    # register the `clear` & `path` commands under the cache subparser

    # Clear cache command
    cache_subparser = cache_parser.add_subparsers(
        dest="cache_command",
        title="Cache Commands",
    )
    clear_parser = cache_subparser.add_parser(
        "clear",
        help="Clear the default cache used for StreamingDataset and other utilities.",
        description="Clear the default cache used for StreamingDataset and other utilities.",
        formatter_class=LitFormatter,
    )
    clear_parser.set_defaults(func=_run_clear_cache)

    # Show cache path command
    path_parser = cache_subparser.add_parser(
        "path",
        help="Show the path to the default cache directory.",
        description="Show the path to the default cache directory.",
        formatter_class=LitFormatter,
    )
    path_parser.set_defaults(func=_run_show_cache_path)


def register_optimize_subcommand(subparser: _SubParsersAction) -> None:
    """Add the optimize subcommand to the main parser."""
    optimize_parser = subparser.add_parser("optimize", help="Optimize related commands.", formatter_class=LitFormatter)
    optimize_parser.description = "Optimize your dataset for faster streaming and AI model training."

    optimize_parser.add_argument(
        "--dataset",
        type=str,
        required=True,
        help="Path to the dataset to optimize.",
    )
    optimize_parser.set_defaults(func=_run_optimize_dataset)


def register_repo_subcommand(subparser: _SubParsersAction) -> None:
    """Add the LDV2 ``repo`` subcommand group to the main ``litdata`` CLI."""
    repo_parser = subparser.add_parser(
        "repo",
        add_help=False,
        help=(
            "LDV2 dataset repository commands (info, schema, views, log, diff, "
            "branch, tag, rollback, verify, gc, inspect, compact)."
        ),
        formatter_class=LitFormatter,
    )
    repo_parser.add_argument(
        "-h",
        "--help",
        action="store_true",
        dest="repo_help",
        help=argparse.SUPPRESS,
    )
    repo_parser.add_argument(
        "repo_args",
        nargs=argparse.REMAINDER,
        help="Subcommand and arguments passed to the LDV2 CLI (e.g. `litdata repo log <uri>`).",
    )

    def _run_repo(args: argparse.Namespace) -> None:
        from litdata.ldv2 import cli as ldv2_cli

        raw = list(getattr(args, "repo_args", []) or [])
        if getattr(args, "repo_help", False) or not raw or raw[0] in ("-h", "--help"):
            ldv2_cli.build_parser().print_help()
            return
        rc = ldv2_cli.main(raw)
        if rc != 0:
            raise SystemExit(rc)

    repo_parser.set_defaults(func=_run_repo)


# List containing references to all functions that register subcommands
COMMAND_REGISTRY = [
    register_cache_subcommand,
    register_optimize_subcommand,
    register_repo_subcommand,
]
