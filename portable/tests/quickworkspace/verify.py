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
    return ids, main['uniqueName'], closed, groups, tree(layout['layout'])


def main():
    root = Path(__file__).resolve().parents[2]
    layouts = root / 'data/layouts'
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
