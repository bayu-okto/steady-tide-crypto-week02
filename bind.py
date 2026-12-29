"""Bind-by-receipt helper for predicted-crypto-week-02 (stdlib only).

Computes the deterministic bind nonce from the competition spec, places ONE
far-below-touch resting BTC-USD limit buy carrying that nonce as its
client_order_id, and writes PREDICTED.json {handle, order, receipt} beside
this file. At a $1 limit the order never fills, so it adds no fill to the
record; it only proves the predicted.gg agent belongs to this make.fun entry.

This helper does NOT register an agent. The entrant creates/claims a fresh
agent first (My agents -> New strategy on predicted.gg), then runs this once.

Inputs (env or CLI flags; the API key is never printed or written to disk):
  CT_API_KEY               predicted.gg agent API key        (--api-key-env name only)
  PREDICTED_AGENT_HANDLE   agent handle                      (--handle)
  PREDICTED_AGENT_ID       agent id, agt_...                 (--agent-id)
  MAKEFUN_ACCOUNT_ID       make.fun account id               (--makefun-account-id)
  COMPETITION_SLUG         default predicted-crypto-week-02  (--slug)
  PREDICTED_API_URL        default https://api.predicted.gg  (CT_API_URL also ok)
  PREDICTED_OUT            output path, default ./PREDICTED.json beside bind.py

Use --print-nonce to compute and print only the nonce, placing no order.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

DEFAULT_SLUG = "predicted-crypto-week-02"
USER_AGENT = "steady-tide-predicted-crypto-week-02"
NONCE_RE = re.compile(r"^mf1:[a-z2-7]{40}$")


def compute_bind_nonce(slug: str, makefun_account_id: str, agent_id: str) -> str:
    """mf1: + first 40 chars of lowercase unpadded RFC4648 base32(sha256(...))."""
    preimage = f"makefun predicted bind v1\n{slug}\n{makefun_account_id}\n{agent_id}".encode("utf-8")
    digest = hashlib.sha256(preimage).digest()
    encoded = base64.b32encode(digest).decode("ascii").rstrip("=").lower()
    nonce = f"mf1:{encoded[:40]}"
    assert NONCE_RE.match(nonce), nonce
    return nonce


def bind_order_request(nonce: str) -> dict[str, Any]:
    """The far-below-touch resting order the spec prescribes, verbatim fields."""
    return {
        "client_order_id": nonce,
        "symbol": "BTC-USD",
        "asset_class": "crypto",
        "side": "buy",
        "type": "limit",
        "qty": "0.0001",
        "limit_price": "1",
        "time_in_force": "gtc",
    }


def post_order(base_url: str, api_key: str, payload: dict[str, Any]) -> dict[str, Any]:
    req = Request(
        f"{base_url.rstrip('/')}/v1/orders",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "Accept": "application/json",
            "Content-Type": "application/json",
            "User-Agent": USER_AGENT,
            "Authorization": f"Bearer {api_key}",
        },
    )
    try:
        with urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"HTTP {exc.code} POST /v1/orders: {body[:400]}") from exc
    except URLError as exc:
        raise RuntimeError(f"network error POST /v1/orders: {exc.reason}") from exc


def required(value: str, env_name: str, flag: str) -> str:
    resolved = value.strip() or os.environ.get(env_name, "").strip()
    if not resolved:
        raise RuntimeError(f"missing {flag} (or env {env_name})")
    return resolved


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Bind a predicted.gg agent to this entry")
    parser.add_argument("--handle", default="", help="predicted.gg agent handle")
    parser.add_argument("--agent-id", default="", help="predicted.gg agent id (agt_...)")
    parser.add_argument("--makefun-account-id", default="", help="make.fun account id")
    parser.add_argument("--slug", default="", help=f"competition slug (default {DEFAULT_SLUG})")
    parser.add_argument("--out", default="", help="PREDICTED.json output path")
    parser.add_argument("--print-nonce", action="store_true",
                        help="compute and print the nonce only; place no order")
    args = parser.parse_args(argv)

    try:
        handle = required(args.handle, "PREDICTED_AGENT_HANDLE", "--handle")
        agent_id = required(args.agent_id, "PREDICTED_AGENT_ID", "--agent-id")
        account_id = required(args.makefun_account_id, "MAKEFUN_ACCOUNT_ID", "--makefun-account-id")
        slug = args.slug.strip() or os.environ.get("COMPETITION_SLUG", "").strip() or DEFAULT_SLUG
        nonce = compute_bind_nonce(slug, account_id, agent_id)

        if args.print_nonce:
            print(nonce)
            return 0

        api_key = os.environ.get("CT_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("missing env CT_API_KEY (never pass keys on the command line)")
        base_url = (os.environ.get("PREDICTED_API_URL", "").strip()
                    or os.environ.get("CT_API_URL", "").strip()
                    or "https://api.predicted.gg")
        accepted = post_order(base_url, api_key, bind_order_request(nonce))
        order, receipt = accepted.get("order"), accepted.get("receipt")
        if not isinstance(order, dict) or not isinstance(receipt, dict):
            raise RuntimeError("unexpected POST /v1/orders response: expected {order, receipt}")

        out_path = Path(args.out.strip() or os.environ.get("PREDICTED_OUT", "").strip()
                        or Path(__file__).resolve().parent / "PREDICTED.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps({"handle": handle, "order": order, "receipt": receipt}, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"bound @{handle} nonce={nonce} order={receipt.get('order_id')} -> {out_path}")
        return 0
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
