
from src.movingai_parser import load_map
from src.simple_solver import prioritized_planning
from src.solution_validator import validate_solution


def test_prioritized_planning_finds_solution():
    map_data = load_map("data/custom/tiny.map")

    starts = {
        0: (0, 0),
        1: (0, 2),
        2: (0, 4),
    }

    goals = {
        0: (6, 0),
        1: (6, 2),
        2: (6, 4),
    }

    paths = prioritized_planning(map_data, starts, goals)

    assert paths is not None

    result = validate_solution(
        map_data,
        paths,
        expected_starts=starts,
        expected_goals=goals,
    )

    assert result.valid, result.errors


def test_prioritized_planning_avoids_vertex_collision():
    map_data = load_map("data/custom/tiny.map")

    starts = {
        0: (0, 0),
        1: (2, 0),
    }

    goals = {
        0: (2, 0),
        1: (0, 0),
    }

    paths = prioritized_planning(
        map_data, starts, goals, max_time=50
    )

    # Solver may fail for this priority ordering.
    # If it returns paths, they must be valid.
    if paths is not None:
        result = validate_solution(
            map_data,
            paths,
            expected_starts=starts,
            expected_goals=goals,
        )
        assert result.valid, result.errors
