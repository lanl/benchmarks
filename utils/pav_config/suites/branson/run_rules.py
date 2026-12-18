"""Prepare the Branson input deck and check the diagnostics for a Pavilion run."""

import math
import os
from pathlib import Path
import re
import sys
from xml.etree import ElementTree


# (T_e, T_r) at timestep 100, in cell order, from the Branson benchmark docs.
MARSHAK_REFERENCE = (
    (0.9864821, 0.98624394), (0.97376231, 0.97335755),
    (0.95987812, 0.95921396), (0.94448294, 0.94359619),
    (0.92838247, 0.92729361), (0.91059797, 0.90933099),
    (0.89041831, 0.88903414), (0.86713097, 0.86559489),
    (0.83972062, 0.83807018), (0.80754477, 0.80583439),
    (0.76586319, 0.76409724), (0.71065544, 0.70892379),
    (0.6190012, 0.61733211), (0.36540211, 0.35970671),
    (0.016821133, 0.016162407), (0.01, 0.0099763705),
    (0.010000399, 0.0099766379), (0.0099989172, 0.0099752306),
    (0.010000684, 0.0099769858), (0.009999951, 0.0099762996),
    (0.0099997415, 0.0099761208), (0.010000476, 0.0099768182),
    (0.0099993136, 0.0099756288), (0.010000237, 0.0099765577),
    (0.010000281, 0.0099765314),
)
MARSHAK_DECK = "marshak_wave_replicated.xml"
CELL_TEMPERATURE_HEADER = "-------- VERBOSE PRINT BLOCK: CELL TEMPERATURE --------"
STEP = re.compile(r"(?m)^Step:[ \t]+(\d+)\b")


def prepare_input():
    input_path = Path("inputs") / os.environ["BRANSON_INPUT"]
    deck = ElementTree.parse(input_path)
    common = deck.find("common")
    if common is None:
        raise ValueError(f"{input_path} has no <common> element")

    photons = int(os.environ["BRANSON_PHOTONS"])
    if not 1 <= photons <= 2**32 - 1:
        raise ValueError("photons must fit Branson's positive 32-bit photon count")
    seed = int(os.environ["BRANSON_SEED"])
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("seed must fit Branson's nonnegative signed 32-bit seed")
    gpu = os.environ["BRANSON_GPU_TRANSPORT"].upper()
    if gpu not in ("TRUE", "FALSE"):
        raise ValueError("use_gpu_transporter must be TRUE or FALSE")

    nodes = int(os.environ["BRANSON_NODES"])
    if nodes > 1 and os.environ.get("UCX_TLS") == "sm,self":
        raise ValueError("multiple nodes require an inter-node MPI transport")
    if (nodes > 1 and common.findtext("dd_transport_type") == "PARTICLE_PASS"
            and common.findtext("mesh_decomposition") == "METIS"
            and os.environ["BRANSON_METIS"].upper() not in ("ON", "TRUE")):
        raise ValueError("this multi-node input requires a build with metis=ON")
    if input_path.name == MARSHAK_DECK and photons < 1_000_000:
        raise ValueError("the Marshak wave reference requires at least one million photons")

    for key, value in (("photons", photons), ("seed", seed), ("use_gpu_transporter", gpu)):
        element = common.find(key)
        if element is None:
            element = ElementTree.SubElement(common, key)
        element.text = str(value)
    deck.write("branson-input.xml", encoding="utf-8")


def read_metrics(step, pattern):
    match = re.search(pattern, step, re.MULTILINE)
    if match is None:
        raise ValueError(f"missing Branson output matching {pattern}")
    values = tuple(float(field) for field in match.groups())
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"non-finite Branson output matching {pattern}")
    return values


def relative_residual(residual, energy):
    if energy == 0:
        return 0.0 if residual == 0 else math.inf
    return abs(residual) / energy


def check_conservation(steps):
    radiation = []
    material = []
    for _, step in steps:
        emission, source = read_metrics(step, r"^Emission E: (\S+), Source E: (\S+),")
        post_material, = read_metrics(step, r"^Pre mat E: \S+ Post mat E: (\S+)")
        rad_residual, = read_metrics(step, r"^Radiation conservation: (\S+)")
        mat_residual, = read_metrics(step, r"^Material conservation: (\S+)")
        radiation.append(relative_residual(rad_residual, abs(emission) + abs(source)))
        material.append(relative_residual(mat_residual, abs(post_material)))

    failed = []
    for name, values in (("radiation", radiation), ("material", material)):
        max_error = max(values)
        print(f"Branson max relative {name} conservation: {max_error:.8g}")
        limit = float(os.environ[f"BRANSON_{name.upper()}_TOLERANCE"])
        if not math.isfinite(limit) or limit < 0:
            raise ValueError(f"{name}_tolerance must be finite and nonnegative")
        if limit and max_error > limit:
            failed.append(f"{name} {max_error:.8g} exceeds {limit:.8g}")
    if failed:
        raise ValueError("; ".join(failed))


def check_marshak(steps):
    cycle, step = steps[-1]
    if cycle != "100":
        raise ValueError(f"expected Marshak wave timestep 100, got {cycle}")
    _, header, table = step.partition(CELL_TEMPERATURE_HEADER)
    if not header:
        raise ValueError("missing Marshak wave temperature table at timestep 100")
    rows = table.strip().splitlines()[1:]
    temperatures = []
    for row in rows:
        fields = row.split()
        if not fields or not fields[0].isdigit():
            break
        if len(fields) != 4 or int(fields[0]) != len(temperatures):
            raise ValueError("unexpected Marshak wave temperature table layout")
        temperatures.append(tuple(map(float, fields[1:3])))
    if len(temperatures) != len(MARSHAK_REFERENCE):
        raise ValueError(f"expected 25 Marshak wave temperatures, got {len(temperatures)}")
    errors = [
        abs(actual - expected) / abs(expected)
        for cell, reference in zip(temperatures, MARSHAK_REFERENCE)
        for actual, expected in zip(cell, reference)
    ]
    max_error = max(errors) if all(map(math.isfinite, errors)) else math.inf
    print(f"Branson Marshak wave max relative temperature error: {max_error:.8g}")
    if max_error > 0.03:
        raise ValueError("Marshak wave temperature differs from the reference by more than 3%")


def check_gpu_transport(log):
    if "GPU kernel not available" in log:
        raise ValueError("Branson fell back to CPU transport")
    ranks_per_node = int(os.environ["BRANSON_TASKS_PER_NODE"])
    expected_ranks = int(os.environ["BRANSON_NODES"]) * ranks_per_node
    bindings = set(re.findall(r"(?m)^rank: (\d+), device: (\d+) bus id:", log))
    ranks = {rank for rank, _ in bindings}
    devices = {device for _, device in bindings}
    if len(bindings) != expected_ranks or len(ranks) != expected_ranks or len(devices) != ranks_per_node:
        raise ValueError(f"expected {expected_ranks} GPU ranks using {ranks_per_node} device ordinals "
                         f"per node, found {len(ranks)} ranks and {len(devices)} device ordinals")


def check_output():
    log = Path("../run.log").read_text()
    if os.environ["BRANSON_GPU_TRANSPORT"].upper() == "TRUE":
        check_gpu_transport(log)
    parts = STEP.split(log)
    steps = list(zip(parts[1::2], parts[2::2]))
    if not steps:
        raise ValueError("missing Branson timestep output")
    check_conservation(steps)
    if Path(os.environ["BRANSON_INPUT"]).name == MARSHAK_DECK:
        check_marshak(steps)


if __name__ == "__main__":
    try:
        {"prepare": prepare_input, "check": check_output}[sys.argv[1]]()
    except (OSError, ValueError, ElementTree.ParseError) as error:
        sys.exit(f"Branson: {error}")
