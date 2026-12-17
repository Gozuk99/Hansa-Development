"""Read the movetext subset of Leo Balan's HTN 0.1.0 draft (see README)."""

from dataclasses import dataclass
import json
import re


PROMO_PROFILE = "leo-33@9993af87d43a530469b28a2f39c19f328e258eab"


class HTNError(ValueError):
    """The record cannot be parsed or faithfully translated."""


@dataclass(frozen=True)
class Item:
    turn: int
    seat: int
    line: int
    column: int
    text: str

    def error(self, message):
        return HTNError(
            f"turn {self.turn}, seat {self.seat}, line {self.line}:{self.column} "
            f"({self.text}): {message}"
        )


@dataclass(frozen=True)
class Turn:
    number: int
    seat: int
    items: tuple[Item, ...]


@dataclass(frozen=True)
class Record:
    headers: dict[str, str]
    turns: tuple[Turn, ...]
    profile: str | None = None


_HEADER = re.compile(r'\[([A-Za-z][A-Za-z0-9]*)[ \t]+("(?:[^"\\\r\n]|\\["\\])*")\]')
_SKIP = re.compile(r"(?:[ \r\n\t]+|\{[^}]*\}|;[^\r\n]*)*")
_TURN = re.compile(r"([1-9][0-9]*)[.][ \t]+([1-5]):")
_ROUTE = r"[A-Z]{3}-[A-Z]{3}"
_SPACE = _ROUTE + r"\.[1-9][0-9]*"
_STEP = rf"{_SPACE}<?>{_SPACE}"
_MARKER = r"(?:EX|M3|AP|DV|A3|A4)[gs]"
_OFFICE = r"[A-Z]{3}#a?[1-9][0-9]*"
_REWARD = r"(?:>[A-Z]{3}|>>[A-Z]{3}:[tm]:[gs]|\^[APBKL]@[A-Z]{3}|\$[1-4])"
_PLACE = rf"[tm]@{_SPACE}(?:<{_SPACE})?"
_PERM = (
    rf"(?:DP|GC\[[A-Z]{{3}}:[tm]\]|M2(?:\[{_STEP}(?:,{_STEP})*\])?"
    rf"|P[2W](?:\[{_PLACE}(?:,{_PLACE})?\])?)"
)
_LIFT = rf"(?:-{_SPACE}|\+{_SPACE}<{_SPACE})"
_RESPONSE = rf"(?:R[tm][ \t]+{_SPACE}|A[tm][ \t]+{_SPACE}(?:<{_SPACE})?|A-|IT[tm-])"


def _item_pattern(*, promo=False):
    block = r"(?:[ \t]+\[BP=(?:tt|tm|mm|t|m)\])?" if promo else ""
    promo_draw = "|TR|BL|XB" if promo else ""
    deployment = rf"|B[ \t]+(?:(?:TR|BL)s\[{_ROUTE}\]|XBs\[[1-5],{_MARKER}\])" if promo else ""
    tribute = r"|\([1-5]:[ \t]*TR(?:tt|tm|mm|t|m|-)[ \t]*\)" if promo else ""
    return re.compile(
        rf"(?:I(?:[0-9]+t)?(?:[0-9]+m)?|P[tm][ \t]+{_SPACE}{block}"
        rf"|D[tm][ \t]+{_SPACE}[ \t]+-[tm]{{1,2}}"
        rf"|M(?:[ \t]+{_STEP})+|C[ \t]+{_ROUTE}(?:[ \t]+{_REWARD})?"
        rf"(?:[ \t]+=(?:EX|M3|AP|DV|A3|A4{promo_draw}))?(?:[ \t]+\+{_PERM})?"
        rf"|B[ \t]+{_MARKER}(?:\[(?:[APBKL]|{_OFFICE},{_OFFICE}|{_LIFT}(?:,{_LIFT})*)\])?"
        rf"|F[ \t]+[A-Z]{{2}}\[{_MARKER},{_MARKER}\]|\*{_ROUTE}"
        rf"|\([1-5]:(?:[ \t]*{_RESPONSE})+[ \t]*\){deployment}{tribute})"
        r"(?=$|[ \t\r\n{;(!?])"
    )


_ITEM = _item_pattern()
_PROMO_ITEM = _item_pattern(promo=True)
_GLYPH = re.compile(r"[!?]{1,2}")


def parse(text: str, *, profile: str | None = None) -> Record:
    """Parse a complete game or a prefix ending at an item boundary."""
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    if profile not in (None, PROMO_PROFILE):
        raise HTNError("Unknown experimental HTN profile")
    item_pattern = _PROMO_ITEM if profile is not None else _ITEM
    headers = {}
    turns = []
    items = []
    number = seat = 0
    pos = 0
    line = 1
    while True:
        start = _SKIP.match(text, pos).end()
        line += text.count("\n", pos, start)
        if start == len(text):
            break
        column = start - text.rfind("\n", 0, start)
        where = f"line {line}:{column}"
        if not number and (header := _HEADER.match(text, start)):
            tag, raw = header.groups()
            if tag in headers:
                raise HTNError(f"{where}: duplicate {tag}")
            try:
                headers[tag] = json.loads(raw)
            except json.JSONDecodeError as error:
                value_column = column + header.start(2) - start + error.pos
                raise HTNError(f"line {line}:{value_column}: Invalid {tag} header value") from error
            pos = header.end()
        elif turn := _TURN.match(text, start):
            if number:
                turns.append(Turn(number, seat, tuple(items)))
            try:
                number = int(turn[1])
            except ValueError as error:
                raise HTNError(f"{where}: Invalid turn number") from error
            seat = int(turn[2])
            items = []
            pos = turn.end()
        elif number and (match := item_pattern.match(text, start)):
            item = " ".join(match.group().split())
            items.append(Item(number, seat, line, column, item))
            pos = match.end()
            if glyph := _GLYPH.match(text, pos):
                pos = glyph.end()
        else:
            fragment = text[start : start + 64].split("\n")[0]
            raise HTNError(
                f"turn {number}, seat {seat}, {where}: invalid or unsupported HTN near {fragment!r}"
            )
        if pos < len(text) and text[pos] not in " \t\n{;(":
            raise HTNError(f"{where}: missing separator")
    if number:
        turns.append(Turn(number, seat, tuple(items)))
    for tag in ("Spec", "Board", "BoardVersion", "Players", "Modules"):
        if tag not in headers:
            raise HTNError(f"Missing {tag} header")
    if headers["Spec"] != "0.1.0-draft" or headers["BoardVersion"] != "1":
        raise HTNError("Only HTN 0.1.0-draft and BoardVersion 1 are supported")
    return Record(headers, tuple(turns), profile)
