import hashlib
import json
import logging
import os
from collections.abc import Callable, Iterable
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from xml.etree import ElementTree as ET


_TEXTURES = Path(__file__).resolve().parent / "texture"
_LAYERS = ("ground", "object", "com", "item")
_MAP_LOCKS = tuple(Lock() for _ in range(16))


def _relative_path(path: Path, directory: Path) -> str:
    try:
        return Path(os.path.relpath(path, directory)).as_posix()
    except ValueError:
        return path.as_posix()


def _read_plan(reply):
    if isinstance(reply, str):
        lines = reply.strip().splitlines()
        if len(lines) >= 2 and lines[0].startswith("```") and lines[-1].strip() == "```":
            reply = "\n".join(lines[1:-1])
        reply = json.loads(reply)
    if not isinstance(reply, dict):
        raise ValueError("The model must return a JSON object.")
    return reply


def _make_layer(width, height, regions, tilesets, first_gids):
    cells = [[0] * width for _ in range(height)]
    for region in regions:
        name, tile = region["tileset"], region["tile"]
        x, y = region["x"], region["y"]
        w, h = region.get("w", 1), region.get("h", 1)
        mode = region.get("mode", "stamp")
        columns, count = tilesets[name]
        if not all(type(value) is int for value in (tile, x, y, w, h)):
            raise ValueError("Tile indices, coordinates and sizes must be integers.")
        if w < 1 or h < 1 or x < 0 or y < 0 or x + w > width or y + h > height:
            raise ValueError(f"Region at ({x}, {y}) extends outside the map.")
        if mode not in ("fill", "stamp") or not 0 <= tile < count:
            raise ValueError(f"Invalid mode or local tile index for {name}.")
        if mode == "stamp" and (tile % columns + w > columns or tile + (h - 1) * columns + w > count):
            raise ValueError(f"Sprite at tile {tile} extends outside {name}.")
        for dy in range(h):
            for dx in range(w):
                offset = dy * columns + dx if mode == "stamp" else 0
                cells[y + dy][x + dx] = first_gids[name] + tile + offset
    return "\n" + ",\n".join(",".join(map(str, row)) for row in cells) + "\n"


def generate_scene_map(
    scene: str,
    call_model: Callable[[str], str | dict],
    output_path: str | Path,
) -> Path:
    """Generate a Tiled map using a caller-supplied text or structured-output model."""
    if not scene.strip():
        raise ValueError("A scene description is required.")
    target = Path(output_path).expanduser().resolve()
    if target.suffix.lower() != ".tmx":
        raise ValueError("The output path must end in .tmx.")

    tilesets = {}
    for path in sorted(_TEXTURES.glob("*.tsx")):
        attrs = ET.parse(path).getroot().attrib
        if attrs["tilewidth"] == attrs["tileheight"] == "48":
            tilesets[path.stem] = (int(attrs["columns"]), int(attrs["tilecount"]))
    if not tilesets:
        raise FileNotFoundError(f"No 48-pixel tilesets found in {_TEXTURES}.")

    catalog = "\n".join(f"{name}: {cols} columns, {count} tiles" for name, (cols, count) in tilesets.items())
    prompt = (
        "Design a top-down tile map for the scene below. Choose its layout, floors and furniture. "
        "Return one JSON object with integer width and height (1 to 128 tiles) and a layers object. "
        "Use a ground layer covering the floor and optional object, com and item layers. "
        "Each layer is an ordered array of rectangles; later entries paint over earlier ones. "
        "Coordinates start at the top left. Use tileset names exactly as listed. "
        "tile is the zero-based index in the tileset, numbered left to right, row by row. "
        "mode fill repeats one tile. mode stamp copies a w by h rectangle from the tileset, "
        "starting at tile. Both rectangles must fit. The defaults are stamp, w=1 and h=1.\n"
        'Example shape: {"width":12,"height":10,"layers":{"ground":[{"tileset":"Room_Builder_Floors_48x48",'
        '"tile":50,"x":0,"y":0,"w":12,"h":10,"mode":"fill"}],"object":[]}}\n'
        "Available sprites include a table (1_Generic_48x48 tile 80, 4 by 3), a chair "
        "(1_Generic_48x48 tile 176, 1 by 2), and cars (car1, car2 or car3 tile 0, 5 by 2). "
        "For pavement use Room_Builder_3d_walls_48x48 tile 276.\n"
        f"Tilesets:\n{catalog}\n\nScene:\n{scene}"
    )
    plan = _read_plan(call_model(prompt))
    width, height = plan.get("width"), plan.get("height")
    if not all(type(n) is int and 1 <= n <= 128 for n in (width, height)):
        raise ValueError("Map dimensions must be integers between 1 and 128.")
    layers = plan.get("layers")
    if not isinstance(layers, dict) or not layers.get("ground") or set(layers).difference(_LAYERS):
        raise ValueError("Expected a ground layer and optional object, com and item layers.")
    if not all(isinstance(regions, list) for regions in layers.values()):
        raise ValueError("Each tile layer must be a list of rectangles.")

    root = ET.Element("map", version="1.10", orientation="orthogonal", renderorder="right-down",
                      width=str(width), height=str(height), tilewidth="48", tileheight="48", infinite="0")
    used = {region["tileset"] for regions in layers.values() for region in regions}
    first_gids = {}
    next_gid = 1
    for name in sorted(used):
        if name not in tilesets:
            raise ValueError(f"Unknown tileset: {name}")
        source = _relative_path(_TEXTURES / f"{name}.tsx", target.parent)
        ET.SubElement(root, "tileset", firstgid=str(next_gid), source=source)
        first_gids[name] = next_gid
        next_gid += tilesets[name][1]
    for layer_id, name in enumerate((name for name in _LAYERS if name in layers), start=1):
        layer = ET.SubElement(root, "layer", id=str(layer_id), name=name, width=str(width), height=str(height))
        ET.SubElement(layer, "data", encoding="csv").text = _make_layer(width, height, layers[name], tilesets, first_gids)

    ET.indent(root)
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=target.parent) as directory:
        pending = Path(directory) / target.name
        ET.ElementTree(root).write(pending, encoding="utf-8", xml_declaration=True)
        pending.replace(target)
    return target


def case_scene_maps(
    scenes: Iterable[str],
    call_model: Callable[[str], str | dict] | None = None,
    *,
    saved_maps: dict[str, Path] | None = None,
) -> dict[str, Path]:
    """Find or generate one map per distinct scene in a case."""
    maps = {}
    for scene in dict.fromkeys(s.strip() for s in scenes if isinstance(s, str) and s.strip()):
        if saved_maps and scene in saved_maps:
            saved = Path(os.path.abspath(saved_maps[scene]))
            if saved.is_relative_to(_TEXTURES) and saved.suffix.lower() == ".tmx":
                saved = saved.resolve()
                if saved.is_relative_to(_TEXTURES) and saved.is_file():
                    maps[scene] = saved
                    continue
        digest = hashlib.sha256(scene.encode("utf-8")).hexdigest()
        target = _TEXTURES / "maps" / f"{digest}.tmx"
        if not target.is_file() and call_model is not None:
            lock = _MAP_LOCKS[int(digest[0], 16)]
            with lock:
                if not target.is_file():
                    try:
                        generate_scene_map(scene, call_model, target)
                    except Exception as exc:
                        logging.getLogger(__name__).warning(
                            "Map generation failed for %r (%s)", scene, type(exc).__name__
                        )
        if target.is_file():
            maps[scene] = target
    return maps


def relative_map_paths(maps: dict[str, Path], directory: Path) -> dict[str, str]:
    return {scene: _relative_path(path, directory) for scene, path in maps.items()}
