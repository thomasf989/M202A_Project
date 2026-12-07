"""Select a reader from the prepared capture format."""
from pathlib import Path
from .polycam import Capture


def load_capture(root, alignment='forward', depth_scale=.001):
    if (Path(root) / 'references.json').is_file():
        from .posed import PosedCapture
        capture=PosedCapture(root)
        if (Path(root)/'go2_room.json').is_file():capture.dataset_format='go2'
        return capture
    if (Path(root)/'go2_room.json').is_file():
        from types import SimpleNamespace
        return SimpleNamespace(dataset_format='go2',root=Path(root),glb=Path(root)/'room.glb',ids=[],reference_ids=[],query_ids=[])
    if (Path(root) / 'seven_scenes.json').is_file():
        from .seven_scenes import SevenScenesCapture
        return SevenScenesCapture(root)
    return Capture(root, alignment, depth_scale)

