"""Persistent desktop room data, independent of the program's release folder."""
from pathlib import Path


def default_storage():
    return (Path.home() / 'Library' / 'Mobile Documents' / 'com~apple~CloudDocs' /
            'UCLA' / '2026 Fall' / 'ECE M202A' / 'Project' / 'RoomLocateData')


def storage_directory(output=None):
    return (Path(output).expanduser() if output is not None else default_storage()).resolve()
