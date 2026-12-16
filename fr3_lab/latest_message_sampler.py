"""Timestamp-aware latest-message sampling for fixed-rate data recording."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Iterable, Mapping, Sequence


@dataclass(frozen=True)
class CachedMessage:
    message: Any
    sequence: int
    timestamp_ns: int


@dataclass(frozen=True)
class LatestSnapshot:
    messages: dict[str, Any]
    source_timestamps: dict[str, float]
    source_sequences: dict[str, int]
    source_ages_ms: dict[str, float]
    source_repeated: dict[str, bool]


class LatestMessageSampler:
    """Cache topics independently and sample their latest complete state.

    Topics in a synchronized group must share an exact ROS header timestamp.
    This keeps a GelSight RGB message paired with the Marker message generated
    from the same camera frame, and keeps robot-state fields from one publish
    cycle together. Topics outside groups are sampled independently.
    """

    def __init__(
        self,
        topic_names: Iterable[str],
        synchronized_groups: Sequence[Sequence[str]] = (),
        optional_topic_names: Iterable[str] = (),
        cache_size: int = 40,
    ) -> None:
        if cache_size < 2:
            raise ValueError("cache_size must be at least 2")

        self.topic_names = tuple(topic_names)
        if not self.topic_names:
            raise ValueError("at least one topic is required")
        if len(set(self.topic_names)) != len(self.topic_names):
            raise ValueError("topic names must be unique")

        known_topics = set(self.topic_names)
        self.optional_topics = frozenset(optional_topic_names)
        unknown_optional = self.optional_topics - known_topics
        if unknown_optional:
            raise ValueError(
                f"unknown optional topics: {sorted(unknown_optional)}"
            )
        grouped_topics: set[str] = set()
        groups: list[tuple[str, ...]] = []
        for raw_group in synchronized_groups:
            group = tuple(raw_group)
            if len(group) < 2:
                raise ValueError("synchronized groups must contain at least two topics")
            unknown = set(group) - known_topics
            if unknown:
                raise ValueError(f"unknown topics in synchronized group: {sorted(unknown)}")
            overlap = set(group) & grouped_topics
            if overlap:
                raise ValueError(f"topics occur in multiple groups: {sorted(overlap)}")
            grouped_topics.update(group)
            groups.append(group)

        self.synchronized_groups = tuple(groups)
        self.independent_topics = tuple(
            topic for topic in self.topic_names if topic not in grouped_topics
        )
        self._caches: dict[str, deque[CachedMessage]] = {
            topic: deque(maxlen=cache_size) for topic in self.topic_names
        }
        self._next_sequence = {topic: 0 for topic in self.topic_names}
        self._last_sampled_sequence: dict[str, int] = {}

    def add(self, topic: str, message: Any, timestamp_ns: int) -> int:
        if topic not in self._caches:
            raise KeyError(f"unknown topic: {topic}")
        sequence = self._next_sequence[topic]
        self._next_sequence[topic] += 1
        self._caches[topic].append(
            CachedMessage(
                message=message,
                sequence=sequence,
                timestamp_ns=int(timestamp_ns),
            )
        )
        return sequence

    def reset_emission_history(self) -> None:
        """Make the first snapshot of a new episode non-repeated.

        Topic caches and monotonically increasing source sequence numbers are
        intentionally retained while the recorder is waiting between episodes.
        """

        self._last_sampled_sequence.clear()

    @staticmethod
    def _latest_not_after(
        cache: deque[CachedMessage], sample_timestamp_ns: int
    ) -> CachedMessage | None:
        for item in reversed(cache):
            if item.timestamp_ns <= sample_timestamp_ns:
                return item
        return None

    def _select_group(
        self, group: Sequence[str], sample_timestamp_ns: int
    ) -> dict[str, CachedMessage] | None:
        by_topic: dict[str, Mapping[int, CachedMessage]] = {}
        common_timestamps: set[int] | None = None
        required_topics = [
            topic for topic in group if topic not in self.optional_topics
        ]
        if not required_topics:
            raise ValueError("a synchronized group cannot be entirely optional")

        for topic in required_topics:
            eligible = {
                item.timestamp_ns: item
                for item in self._caches[topic]
                if item.timestamp_ns <= sample_timestamp_ns
            }
            if not eligible:
                return None
            by_topic[topic] = eligible
            timestamps = set(eligible)
            common_timestamps = (
                timestamps
                if common_timestamps is None
                else common_timestamps & timestamps
            )
        if not common_timestamps:
            return None
        timestamp_ns = max(common_timestamps)
        selected = {
            topic: by_topic[topic][timestamp_ns]
            for topic in required_topics
        }
        # Optional extensions such as reset metadata must belong to the exact
        # same robot publisher cycle. If an older publisher does not provide
        # them, omit only those messages instead of blocking the whole sample.
        for topic in group:
            if topic not in self.optional_topics:
                continue
            match = next(
                (
                    item
                    for item in reversed(self._caches[topic])
                    if item.timestamp_ns == timestamp_ns
                ),
                None,
            )
            if match is not None:
                selected[topic] = match
        return selected

    def snapshot(
        self,
        sample_timestamp_ns: int,
        max_source_age_ns: int,
    ) -> tuple[LatestSnapshot | None, str | None]:
        selected: dict[str, CachedMessage] = {}

        for group in self.synchronized_groups:
            missing_required = [
                topic
                for topic in group
                if topic not in self.optional_topics
                and self._latest_not_after(
                    self._caches[topic], sample_timestamp_ns
                ) is None
            ]
            if missing_required:
                return None, "waiting for required topic(s): " + ", ".join(
                    missing_required
                )
            group_selection = self._select_group(group, sample_timestamp_ns)
            if group_selection is None:
                latest_timestamps = {
                    topic: self._caches[topic][-1].timestamp_ns
                    for topic in group
                    if topic not in self.optional_topics
                    and self._caches[topic]
                }
                return (
                    None,
                    "waiting for timestamp-matched required group: "
                    f"{latest_timestamps}",
                )
            selected.update(group_selection)

        for topic in self.independent_topics:
            item = self._latest_not_after(self._caches[topic], sample_timestamp_ns)
            if item is None:
                if topic in self.optional_topics:
                    continue
                return None, f"waiting for topic: {topic}"
            selected[topic] = item

        source_ages_ns = {
            topic: sample_timestamp_ns - item.timestamp_ns
            for topic, item in selected.items()
        }
        stale_topics = {
            topic: age_ns
            for topic, age_ns in source_ages_ns.items()
            if age_ns > max_source_age_ns
        }
        if stale_topics:
            detail = ", ".join(
                f"{topic}={age_ns / 1e6:.1f}ms"
                for topic, age_ns in sorted(stale_topics.items())
            )
            return None, f"stale source data: {detail}"

        source_sequences = {
            topic: (
                selected[topic].sequence if topic in selected else -1
            )
            for topic in self.topic_names
        }
        source_repeated = {
            topic: (
                self._last_sampled_sequence.get(topic)
                == selected[topic].sequence
                if topic in selected
                else False
            )
            for topic in self.topic_names
        }
        self._last_sampled_sequence.update(
            {
                topic: item.sequence
                for topic, item in selected.items()
            }
        )

        return LatestSnapshot(
            messages={topic: item.message for topic, item in selected.items()},
            source_timestamps={
                topic: (
                    selected[topic].timestamp_ns / 1e9
                    if topic in selected
                    else float("nan")
                )
                for topic in self.topic_names
            },
            source_sequences=source_sequences,
            source_ages_ms={
                topic: (
                    source_ages_ns[topic] / 1e6
                    if topic in source_ages_ns
                    else -1.0
                )
                for topic in self.topic_names
            },
            source_repeated=source_repeated,
        ), None
