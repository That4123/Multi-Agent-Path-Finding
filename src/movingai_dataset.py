"""Discovery and scenario resolution for MovingAI MAPF datasets.

Expected directory layout under ``data/movingAI`` (one folder per map)::

    data/movingAI/
        <dataset_name>/
            <map_stem>.map
            scen-even/
                <map_stem>-even-1.scen
                ...
            scen-random/
                <map_stem>-random-1.scen
                ...

Files in ``scen-even`` or ``scen-random`` that belong to a different map stem
are automatically ignored.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


DEFAULT_MOVINGAI_ROOT = Path("data/movingAI")
SCENARIO_TYPES = ("even", "random")

_SCEN_PATTERN_TEMPLATE = r"^{stem}-{scen_type}-(\d+)\.scen$"


@dataclass(frozen=True)
class MovingAIDataset:
    """One MovingAI map together with its even and random scenario files."""

    name: str
    map_stem: str
    map_path: Path
    scenarios: Dict[str, Dict[int, Path]]

    def available_types(self) -> List[str]:
        return [t for t in SCENARIO_TYPES if self.scenarios.get(t)]

    def scenario_ids(self, scen_type: str) -> List[int]:
        scen_type = _normalize_scen_type(scen_type)
        return sorted(self.scenarios.get(scen_type, {}).keys())

    def get_scenario_path(self, scen_type: str, scen_id: int) -> Path:
        scen_type = _normalize_scen_type(scen_type)
        by_id = self.scenarios.get(scen_type, {})
        if scen_id not in by_id:
            available = sorted(by_id.keys())
            raise ValueError(
                "Scenario {} ({}) not found for dataset '{}'. Available IDs: {}".format(
                    scen_id, scen_type, self.name, available
                )
            )
        return by_id[scen_id]

    def get_scenario_paths(
        self,
        scen_type: str,
        scen_ids: Optional[List[int]] = None,
        limit: Optional[int] = None,
    ) -> List[Tuple[int, Path]]:
        """Return ``[(scen_id, path), ...]`` sorted by scenario ID."""
        scen_type = _normalize_scen_type(scen_type)
        by_id = self.scenarios.get(scen_type, {})
        if not by_id:
            return []

        if scen_ids is not None:
            return [(sid, self.get_scenario_path(scen_type, sid)) for sid in scen_ids]

        ids = sorted(by_id.keys())
        if limit is not None:
            ids = ids[:limit]
        return [(sid, by_id[sid]) for sid in ids]


def _normalize_scen_type(scen_type: str) -> str:
    value = str(scen_type).strip().lower()
    if value not in SCENARIO_TYPES:
        raise ValueError(
            "Invalid scenario type '{}'. Expected one of: {}".format(
                scen_type, ", ".join(SCENARIO_TYPES)
            )
        )
    return value


def _scan_scen_dir(scen_dir: Path, map_stem: str, scen_type: str) -> Dict[int, Path]:
    if not scen_dir.is_dir():
        return {}
    pattern = re.compile(
        _SCEN_PATTERN_TEMPLATE.format(
            stem=re.escape(map_stem),
            scen_type=re.escape(scen_type),
        ),
        re.IGNORECASE,
    )
    found: Dict[int, Path] = {}
    for entry in scen_dir.iterdir():
        if not entry.is_file():
            continue
        match = pattern.match(entry.name)
        if match:
            found[int(match.group(1))] = entry
    return dict(sorted(found.items()))


def discover_datasets(
    root: Path | str = DEFAULT_MOVINGAI_ROOT,
) -> Dict[str, MovingAIDataset]:
    """Discover all MovingAI datasets under ``root``.

    Returns a dictionary keyed by dataset folder name (sorted alphabetically).
    """
    root_path = Path(root)
    datasets: Dict[str, MovingAIDataset] = {}
    if not root_path.is_dir():
        return datasets

    for subdir in sorted(root_path.iterdir()):
        if not subdir.is_dir():
            continue
        map_files = sorted(subdir.glob("*.map"))
        if not map_files:
            continue
        # Prefer a .map file matching the folder name if multiple exist.
        map_path = next(
            (m for m in map_files if m.stem == subdir.name),
            map_files[0],
        )
        map_stem = map_path.stem
        scenarios = {
            scen_type: _scan_scen_dir(
                subdir / f"scen-{scen_type}", map_stem, scen_type
            )
            for scen_type in SCENARIO_TYPES
        }
        datasets[subdir.name] = MovingAIDataset(
            name=subdir.name,
            map_stem=map_stem,
            map_path=map_path,
            scenarios=scenarios,
        )

    return datasets


def get_dataset(
    name: str,
    root: Path | str = DEFAULT_MOVINGAI_ROOT,
) -> MovingAIDataset:
    """Look up a dataset by folder name or map stem."""
    datasets = discover_datasets(root)
    if name in datasets:
        return datasets[name]
    for dataset in datasets.values():
        if dataset.map_stem == name:
            return dataset
    available = sorted(datasets.keys())
    raise ValueError(
        "Unknown MovingAI dataset '{}'. Available datasets under '{}': {}".format(
            name, root, available
        )
    )


def resolve_scenario(
    dataset_name: str,
    scen_type: str = "even",
    scen_id: int = 1,
    root: Path | str = DEFAULT_MOVINGAI_ROOT,
) -> Tuple[Path, Path]:
    """Resolve ``(map_path, scen_path)`` for a dataset, scenario type, and ID."""
    dataset = get_dataset(dataset_name, root=root)
    scen_path = dataset.get_scenario_path(scen_type, scen_id)
    return dataset.map_path, scen_path


def _count_agents_in_scen(path: Path) -> int:
    count = 0
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if stripped and not stripped.startswith("version"):
            count += 1
    return count


def format_datasets_table(root: Path | str = DEFAULT_MOVINGAI_ROOT) -> str:
    """Return a human-readable summary table of available MovingAI datasets."""
    datasets = discover_datasets(root)
    if not datasets:
        return f"No MovingAI datasets found under {root}"

    lines = [
        f"Available MovingAI datasets under '{root}':",
        f"{'Dataset':<20} {'Map File':<28} {'Even (.scen / agents)':<24} {'Random (.scen / agents)'}",
        "-" * 96,
    ]
    for name, ds in datasets.items():
        even_ids = ds.scenario_ids("even")
        rand_ids = ds.scenario_ids("random")
        even_agents = (
            _count_agents_in_scen(ds.scenarios["even"][even_ids[0]])
            if even_ids
            else 0
        )
        rand_agents = (
            _count_agents_in_scen(ds.scenarios["random"][rand_ids[0]])
            if rand_ids
            else 0
        )
        even_str = f"{len(even_ids)} files (~{even_agents} agents)" if even_ids else "none"
        rand_str = f"{len(rand_ids)} files (~{rand_agents} agents)" if rand_ids else "none"
        lines.append(
            f"{name:<20} {ds.map_path.name:<28} {even_str:<24} {rand_str}"
        )
    return "\n".join(lines)
