"""Dated, operator-supplied token prices for API estimates."""

import json
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

_MILLION = Decimal(1_000_000)


def _rate(value: object) -> Decimal:
    if type(value) not in (str, int, float):
        raise ValueError("Token rates must be decimal numbers")
    try:
        rate = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid token rate") from exc
    if (
        not rate.is_finite()
        or not 0 <= rate <= 1_000_000
        or rate.as_tuple().exponent < -12
    ):
        raise ValueError("Token rates must be finite, nonnegative decimal amounts")
    return rate


@dataclass(frozen=True, slots=True)
class TokenPrice:
    billing: Literal["hosted", "local"]
    effective_on: date
    input_per_million: Decimal = Decimal(0)
    output_per_million: Decimal = Decimal(0)

    def estimate(
        self, input_tokens: int | None, output_tokens: int | None
    ) -> Decimal | None:
        if self.billing == "local":
            return Decimal(0)
        if input_tokens is None or output_tokens is None:
            return None
        return (
            self.input_per_million * input_tokens
            + self.output_per_million * output_tokens
        ) / _MILLION


def load_prices(path: Path) -> dict[str, TokenPrice]:
    value = json.loads(path.read_bytes())
    if value["schema_version"] != 1 or value["currency"] != "USD":
        raise ValueError("Expected a version 1 USD pricing file")
    prices = {}
    for model, row in value["models"].items():
        kind = row["billing"]
        effective = date.fromisoformat(row["effective_on"])
        if not model.strip():
            raise ValueError("Pricing requires a model identifier")
        if kind == "hosted":
            prices[model] = TokenPrice(
                "hosted",
                effective,
                _rate(row["input_per_million"]),
                _rate(row["output_per_million"]),
            )
        elif kind == "local" and row.keys() == {"billing", "effective_on"}:
            prices[model] = TokenPrice("local", effective)
        else:
            raise ValueError("Use hosted prices or a rate-free local billing entry")
    return prices
