# SPDX-License-Identifier: GPL-3.0-only OR LicenseRef-KDE-Accepted-GPL
from pathlib import Path
import json
import subprocess
import sys
import tempfile


def normalized(path):
    data = json.loads(path.read_text())
    main = data['mainWindows'][0]
    layout = main['multiSplitterLayout']
    frames = layout['frames']

    def tree(node):
        if node.get('isContainer'):
            return node['orientation'], [tree(child) for child in node['children']]
        frame = frames.get(node.get('guestId'), {})
        return frame.get('dockWidgets', []), frame.get('currentTabIndex', -1)

    ids = {item['uniqueName'] for item in data['allDockWidgets']}
    closed = set(data['closedDockWidgets'])
    groups = sorted((frame['dockWidgets'], frame['currentTabIndex'])
                    for frame in frames.values() if frame.get('dockWidgets'))
    open_ids = {panel for tabs, _ in groups for panel in tabs}
    if open_ids & closed or ids != closed | open_ids:
        raise ValueError(f"Invalid panel visibility in {path}")
    arrangement = tree(layout['layout'])
    if path.name == 'editing.json':
        if data['wunjoInfo'][0]['vertical']:
            raise ValueError("Editing needs a shared default layout")
        # The bin and inspector span the full height. Only the centre splits
        # vertically, with the timeline directly below the project monitor.
        orientation, columns = arrangement
        if orientation != 1 or len(columns) != 3 or columns[1][0] != 2:
            raise ValueError("Editing needs two side panels and a split centre column")
        left, centre, right = columns
        if (not isinstance(left[0], list) or not isinstance(right[0], list)
                or not {'project_bin', 'clipmonitor'}.issubset(left[0])
                or not {'effect_stack', 'clip_properties', 'chat', 'mixer'}.issubset(right[0])
                or [tabs for tabs, _ in centre[1]] != [['projectmonitor'], ['timeline']]):
            raise ValueError(f"Unexpected panel placement in {path.name}")
    return ids, main['uniqueName'], closed, groups, arrangement


def main():
    root = Path(__file__).resolve().parents[2]
    layouts = root / 'data/layouts'
    # A second built-in variant triggers a dock reset on every aspect change,
    # even if the two files contain exactly the same panels.
    if (layouts / 'editing_vertical.json').exists():
        raise ValueError("Editing should keep the current workspace when the video orientation changes")
    with tempfile.TemporaryDirectory() as results:
        subprocess.run([sys.argv[1], root / 'src/layouts/QuickWorkspace.qml', layouts, results], check=True)
        for source in sorted(layouts.glob('*.json')):
            expected = normalized(source)
            for run in (1, 2):
                actual = normalized(Path(results) / f"{run}-{source.name}")
                if expected != actual:
                    raise ValueError(f"Layout changed in {source.name} on pass {run}")


if __name__ == '__main__':
    main()
