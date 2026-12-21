"""Keep original passages, with a reversible ordering for reviewed evidence."""

import re
from calendar import monthrange
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime

from dent.modules.retrieval.search_index import Index, Match
from dent.system.text import normalize_text

# Only explicit policy dates are interpreted in documents. Ambiguous dates stay neutral.
_DATE = re.compile(
    r"(?<!\d)((?:19|20)\d{2})(?:\s*년(?:\s*(\d{1,2})월(?:\s*(\d{1,2})일)?)?"
    r"|[-./](\d{1,2})[-./](\d{1,2})(?!\d)|(?=\s*(?:시행|적용|기준|판|$)))"
)
_START = re.compile(r"(시행|적용|발효|개정|유효)\s*[:일부터]*\s*$")
_END = re.compile(r"^\s*(?:말\s*)?(?:적용\s*종료|만료|폐지|까지)")
_PAST = re.compile(r"과거|이전\s*(?:규정|판본)|구판|예전|옛날|당시|개정\s*전(?!후)")
_COMPARE = re.compile(r"현재|현행|지금|올해|대비|변화|바뀌|개정\s*전후|이전과|전과\s*후")
# Require an explicit calendar cue for two digits. A term like "24년간" is a duration.
_SHORT_YEAR = re.compile(r"(?<!\d)(\d{2})(?=년(?:도|판|말|\s*(?:기준|시행|대비|당시|\d{1,2}월)))")


def _expand_years(text: str, today: date) -> str:
    def expand(m):
        year = today.year // 100 * 100 + int(m[1])
        return str(year if year <= today.year + 10 else year - 100)

    return _SHORT_YEAR.sub(expand, text)


def _dates(text: str):
    for m in _DATE.finditer(text):
        year, month, day, iso_month, iso_day = m.groups()
        y = int(year)
        mm = int(month or iso_month or 1)
        dd = int(day or iso_day or 1)
        try:
            start = date(y, mm, dd)
            end = (
                start
                if day or iso_day
                else date(y, mm, monthrange(y, mm)[1])
                if month or iso_month
                else date(y, 12, 31)
            )
        except ValueError:
            continue
        yield start, end, text[max(0, m.start() - 12) : m.start()], text[m.end() : m.end() + 14]


@dataclass(frozen=True)
class Period:
    start: date | None = None
    end: date | None = None
    superseded: bool = False

    def priority(self, frame: tuple[date, date] | None, past: bool, today: date) -> tuple[int, str]:
        if frame:
            low, high = frame
            if (self.start and self.start > high) or (self.end and self.end < low):
                return 1, "기준일 밖"
            if self.start and (self.start >= low or self.end or self.start.year == low.year):
                return -1, "기준일 일치"
            return 0, ""
        old = self.superseded or bool(self.end and self.end < today)
        if self.start and self.start > today:
            return 1, "시행 전"
        if old:
            return (-1 if past else 1), "이전 규정"
        if self.start:
            return 0, f"{self.start.year}년 시행"
        return 0, ""


def period(text: str, superseded: bool = False) -> Period:
    starts = set()
    ends = set()
    for start, end, before, after in _dates(text):
        if _END.search(after) or re.search(r"(만료|폐지|종료)일?\s*[: ]*$", before):
            ends.add(end)
        elif _START.search(before) or re.match(r"^\s*(?:판|시행|적용|발효|개정|부터)", after):
            starts.add(start)
    if len(starts) > 1 or len(ends) > 1:
        return Period()
    return Period(next(iter(starts), None), next(iter(ends), None), superseded)


# 시행일만 다른 동일 조항인지 판별한다. 조건에 쓰인 숫자까지 지우면 판본을 잘못 연결한다.
_BANNER = re.compile(
    r"[(\[]\s*(?:(?:시행|적용|발효)일?\s*[:：]?\s*)?"
    r"(?:19|20)\d\d(?:[-./]\d{1,2}[-./]\d{1,2}|년(?:\s*\d{1,2}월\s*\d{1,2}일)?)"
    r"\s*(?:(?:부터\s*)?(?:시행|적용|발효))?\s*[)\]]"
)
_VALUE = re.compile(
    r"(?<![\d.,])\d+(?:,\d{3})*(?:\.\d+)?\s*"
    r"(?P<unit>(?:천|만|억)?\s*원|시간|분|시|일|주|개월|kg|명|개|건|권|회|%)"
    r"(?!\s*(?:이상|이하|미만|초과|당|마다|인\s*경우|부터는|이내인))"
)


def _clause(body: str) -> tuple[str, str] | None:
    """같은 대상·항목과 같은 문장에서 결과 값 하나만 다른 경우에 한한다."""
    markers = list(_BANNER.finditer(body))
    if not markers:
        markers = list(
            re.finditer(
                r"(?:시행|적용|발효)일\s*[:：]\s*(?:19|20)\d\d[-./]\d{1,2}[-./]\d{1,2}(?!\d)", body
            )
        )
    if len(markers) != 1:
        return None
    marker = markers[0]
    if not re.search(r"시행|적용|발효", marker[0]):
        return None
    # 구획 제목이 있으면 마지막 문장 경계 이후의 제목을 사용한다.
    before = body[: marker.start()].strip()
    heading = re.split(r"(?:[.!?。]\s+|\n)", before)[-1].strip()
    if "·" not in heading and "\n" in before:
        heading = before
    rule = body[marker.end() :].strip().rstrip(".。")
    if not (2 <= len(heading) <= 120 and 4 <= len(rule) <= 250) or re.search(r"[.!?。]\s|\n", rule):
        return None
    values = list(_VALUE.finditer(rule))
    if len(values) != 1 or len(re.findall(r"\d+(?:[.,]\d+)*", rule)) != 1:
        return None
    value = values[0]
    if re.match(r"\s*(?:이상|이하|미만|초과|부터\s*혜택|이내|부터\s*할인)", rule[value.end() :]):
        return None
    unit = value["unit"].strip()
    unit = "원" if unit.endswith("원") else unit
    pattern = rule[: value.start()] + "{" + unit + "}" + rule[value.end() :]
    return normalize_text(heading), normalize_text(pattern)


def _editions(bodies, periods, conflicts):
    groups = defaultdict(list)
    for doc, when in periods.items():
        if not when.start or when.end or when.superseded or doc in conflicts:
            continue
        key = _clause(bodies[doc])
        if key:
            groups[key].append(doc)
    result = {}
    for docs in groups.values():
        # 같은 날 서로 다른 값은 충돌 가능성이 있어 자동 판별하지 않는다.
        if len(docs) > 1 and len({periods[n].start for n in docs}) == len(docs):
            series = tuple(sorted(docs, key=lambda n: periods[n].start))
            result.update((n, series) for n in docs)
    return result


class Order:
    """Only collapse identical input or identical complete sets of reviewed facts."""

    def __init__(
        self,
        bodies: Mapping[int, str],
        index: Index | None,
        today: date | None = None,
        *,
        subjects: set[str] | None = None,
    ):
        self.today = today or datetime.now(UTC).astimezone().date()
        self.conflicts = index.conflicts if index else {}
        self.counterparts = index.counterparts if index else {}
        self.headings = {}
        self.periods = {}
        self.groups = {}
        by_doc = defaultdict(set)
        if index:
            for f in index.facts:
                for _, p in f.proofs:
                    by_doc[p.document_id].add(f.number)
        for doc, body in bodies.items():
            if subjects:
                name, sep, _ = body.lstrip().partition("\n")[0].partition(" · ")
                if sep and name.strip() in subjects:
                    self.headings[doc] = name.strip()
            when = period(body, bool(index and doc in index.superseded))
            self.periods[doc] = when
            if doc in self.conflicts:
                self.groups[doc] = ("conflict", doc)
            elif by_doc[doc]:
                self.groups[doc] = ("facts", frozenset(by_doc[doc]), when)
            else:
                self.groups[doc] = ("text", normalize_text(body) or doc)

        self.editions = _editions(bodies, self.periods, self.conflicts)

    def rank(
        self, text: str, matches: Sequence[Match], *, subject: str | None = None
    ) -> list[Match]:
        dates = {(a, b) for a, b, _, _ in _dates(_expand_years(text, self.today))}
        past = bool(_PAST.search(text))
        if len(dates) > 1 or ((dates or past) and _COMPARE.search(text)):
            return list(matches)
        frame = next(iter(dates), None)
        positions = {m.document_id: i for i, m in enumerate(matches)}
        preferred = {}
        for series in set(self.editions.values()):
            present = [n for n in series if n in positions]
            cutoff = frame[1] if frame else self.today
            applicable = [n for n in present if self.periods[n].start <= cutoff]
            if len(applicable) < 2:
                continue
            selected = applicable[-2] if past and not frame else applicable[-1]
            for n in applicable:
                preferred[n] = (selected, applicable)
        priority = {}
        rows = []
        for row in matches:
            doc = row.document_id
            priority[doc], label = self.periods[doc].priority(frame, past, self.today)
            other_editions = []
            if doc in preferred:
                selected, applicable = preferred[doc]
                edition = "더 최근 판본" if doc == applicable[-1] else "구판"
                label = f"{self.periods[doc].start} 시행 · {edition} 추정"
                if doc == selected:
                    positions[doc] = min(positions[n] for n in applicable)
                    other_editions = [n for n in applicable if n != doc]
                else:
                    priority[doc] = 1
                    other_editions = [selected]
            rows.append(replace(row, period=label, editions=other_editions))

        # Do not let a distant date match displace all the semantically close candidates.
        def key(row):
            i = positions[row.document_id]
            weight = priority[row.document_id]
            if weight > 0:
                return i + len(rows)
            return i - (4 if weight < 0 else 0)

        ordered = sorted(rows, key=key)
        if subject and " " in subject:
            # 같은 종류의 지점끼리만 순서를 바꾼다. 적용 시점과 다른 업무의 순위는 유지한다.
            suffix = subject.split(" ", 1)[1]
            slots = defaultdict(list)
            for i, row in enumerate(ordered):
                title = self.headings.get(row.document_id)
                if title and title.partition(" ")[2] == suffix:
                    slots[priority[row.document_id]].append(i)
            for indices in slots.values():
                # 정확한 지점명도 멀리 떨어진 근거를 무조건 앞세우지 않는다.
                def scoped(i):
                    return i - (4 if self.headings[ordered[i].document_id] == subject else 0)

                preferred_rows = [ordered[i] for i in sorted(indices, key=scoped)]
                for i, match in zip(indices, preferred_rows, strict=True):
                    ordered[i] = match
        return ordered

    def finish(self, rows: list[Match], top: int) -> list[Match]:
        lookup = {row.document_id: row for row in rows}
        chosen = {}

        # Reserve each subquestion's first hit before expanding conflicting evidence.
        def add(row):
            group = self.groups[row.document_id]
            item = chosen.get(group)
            if item is None:
                chosen[group] = replace(row, parts=list(row.parts), related=[])
            elif row.document_id != item.document_id and row.document_id not in item.related:
                item.related.append(row.document_id)
                item.parts.extend(p for p in row.parts if p not in item.parts)

        for row in rows:
            if row.parts:
                add(row)
        for row in rows:
            add(row)
            if len(chosen) >= top:
                continue
            for peer in self.conflicts.get(row.document_id, ()):
                other = peer.document_id
                if (
                    row.document_id in self.counterparts
                    and other not in self.counterparts[row.document_id]
                ):
                    continue
                if other == row.document_id or other not in self.groups:
                    continue
                source = lookup.get(other, Match(other, None))
                add(replace(source, paired_with=row.document_id))
                if len(chosen) >= top:
                    break
        return list(chosen.values())[:top]
