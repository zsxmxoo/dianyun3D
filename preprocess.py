from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import trimesh


@dataclass
class MeshStats:
    vertices: int
    faces: int
    components: int
    watertight: bool
    volume: Optional[float]
    area: Optional[float]


@dataclass
class CleanReport:
    input_path: str
    output_path: Optional[str]
    repaired: bool
    before: MeshStats
    after: MeshStats
    removed_components: int


def _safe_split(mesh: trimesh.Trimesh) -> list[trimesh.Trimesh]:
    try:
        return mesh.split(only_watertight=False)
    except ImportError:
        return [mesh]


def _mesh_stats(mesh: trimesh.Trimesh) -> MeshStats:
    volume = None
    area = None
    try:
        volume = float(mesh.volume) if mesh.is_watertight else None
        area = float(mesh.area) if mesh.area is not None else None
    except Exception:
        volume = None
        area = None

    return MeshStats(
        vertices=int(mesh.vertices.shape[0]),
        faces=int(mesh.faces.shape[0]),
        components=int(len(_safe_split(mesh))),
        watertight=bool(mesh.is_watertight),
        volume=volume,
        area=area,
    )


def load_mesh(path: Path) -> trimesh.Trimesh:
    mesh = trimesh.load_mesh(path, force="mesh")
    if not isinstance(mesh, trimesh.Trimesh):
        raise ValueError("Loaded file is not a Trimesh mesh")
    return mesh


def remove_degenerate_faces(mesh: trimesh.Trimesh) -> None:
    if hasattr(mesh, "remove_degenerate_faces"):
        mesh.remove_degenerate_faces()
    else:
        mask = mesh.nondegenerate_faces()
        mesh.update_faces(mask)

    if hasattr(mesh, "remove_duplicate_faces"):
        mesh.remove_duplicate_faces()
    else:
        unique, _ = trimesh.grouping.unique_rows(mesh.faces)
        mesh.update_faces(unique)

    mesh.remove_infinite_values()
    mesh.remove_unreferenced_vertices()


def keep_largest_component(mesh: trimesh.Trimesh) -> int:
    components = _safe_split(mesh)
    if len(components) <= 1:
        return 0

    def component_score(component: trimesh.Trimesh) -> float:
        if component.is_watertight and component.volume is not None:
            return float(component.volume)
        if component.area is not None:
            return float(component.area)
        return 0.0

    components = sorted(components, key=component_score, reverse=True)
    kept = components[0]
    removed = len(components) - 1
    mesh.vertices = kept.vertices
    mesh.faces = kept.faces
    return removed


def clean_mesh(mesh: trimesh.Trimesh, repair: bool = False) -> Dict[str, Any]:
    before = _mesh_stats(mesh)

    mesh.merge_vertices()
    remove_degenerate_faces(mesh)
    removed_components = keep_largest_component(mesh)

    repaired = False
    if repair:
        trimesh.repair.fix_inversion(mesh)
        trimesh.repair.fix_normals(mesh)
        if not mesh.is_watertight:
            mesh.fill_holes()
        repaired = True

    after = _mesh_stats(mesh)

    return {
        "report": CleanReport(
            input_path="",
            output_path=None,
            repaired=repaired,
            before=before,
            after=after,
            removed_components=removed_components,
        ),
        "mesh": mesh,
    }


def write_report(report: CleanReport, output_path: Optional[Path]) -> None:
    if output_path is None:
        return
    output_path.write_text(json.dumps(asdict(report), indent=2, ensure_ascii=False), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="STL mesh load and basic cleaning")
    parser.add_argument("input", type=Path, help="Input STL/mesh file path")
    parser.add_argument("--output", type=Path, help="Output cleaned STL path")
    parser.add_argument("--report", type=Path, help="Output JSON report path")
    parser.add_argument("--repair", action="store_true", help="Attempt watertight repair")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    mesh = load_mesh(args.input)
    result = clean_mesh(mesh, repair=args.repair)
    report: CleanReport = result["report"]
    report.input_path = str(args.input)
    report.output_path = str(args.output) if args.output else None

    if args.output:
        result["mesh"].export(args.output)

    write_report(report, args.report)


if __name__ == "__main__":
    main()
