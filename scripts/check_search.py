"""Check one search service without running an agent or loading GAIA questions.

Example: python scripts/check_search.py --provider public "site:nasa.gov Hubble"
Public search is keyless. OpenAI, Tavily and Brave use their respective accounts and
can incur charges. Print safe transport details and result hosts only.
"""

import argparse
import sys
from pathlib import Path
from urllib.parse import urlsplit

from openai import DefaultHttpxClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gaia_agent import config
from gaia_agent.benchmark import live_search
from gaia_agent.models import Models
from gaia_agent.tools.failures import describe


def main():
    """Probe the same search path used during inference, without fetching results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("query", nargs="?", default="site:docs.python.org pathlib Path glob")
    parser.add_argument("--provider", choices=config.SEARCH_PROVIDERS, default="public")
    parser.add_argument("--process-key", action="store_true", help="Use exported credentials only.")
    args = parser.parse_args()
    source = "process" if args.process_key else "auto"
    events = []
    try:
        key = None
        if args.provider in ("brave", "tavily"):
            key = config.search_credentials(args.provider, source)
        elif args.provider in ("openai", "auto"):
            key = config.batch_key(source, official_only=True)
    except ValueError:
        setting = args.provider.upper() + "_SEARCH_API_KEY" if args.provider in ("brave", "tavily") else "OPENAI_API_KEY"
        print(f"Check {setting} and the selected credential source.", file=sys.stderr)
        return 1
    source_token = config.search_key_source.set(source)
    try:
        if args.provider in ("openai", "auto"):
            with config.create_client(key=key, http_client=DefaultHttpxClient(follow_redirects=False)) as client:
                models = Models(client, config.model_name(), {}, False, max_calls=2, timeout=90)
                models.search_provider = args.provider
                events = models.search_events
                _, links = models.search(args.query)
        else:
            _, links = live_search.search(args.query, events=events, **(key or {}))
    except Exception as exc:
        # Keep raw SDK errors, headers, query strings and result text out of diagnostics.
        code = describe(exc).code
        print(f"Search failed ({code}). Check provider settings and query.", file=sys.stderr)
        return 1
    finally:
        config.search_key_source.reset(source_token)
        for event in events:
            print(f"{event['provider']} · HTTP {event['status'] or 'unknown'} · "
                  f"{event['outcome']} · {event['kept']} links")
    for host in dict.fromkeys(urlsplit(link).hostname for link in links):
        print(host)
    return 0 if links else 1


if __name__ == "__main__":
    sys.exit(main())
