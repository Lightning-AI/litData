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

import sys


def app() -> None:
    if len(sys.argv) > 1 and sys.argv[1] == "repo":
        from litdata.ldv2 import cli as ldv2_cli

        raw = sys.argv[2:]
        if not raw or raw[0] in ("-h", "--help"):
            ldv2_cli.build_parser().print_help()
            return
        rc = ldv2_cli.main(raw)
        if rc != 0:
            raise SystemExit(rc)
        return

    from litdata.cli.parser import parse_args

    args, parser = parse_args()

    if hasattr(args, "func"):
        args.func(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    app()
