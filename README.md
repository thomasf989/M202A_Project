# M202A Project

The project website is in [`index.html`](index.html). Implemented modules are organized in their own directories.

## RoomLocate Desktop 11.26.1

[RoomLocate_Desktop/](RoomLocate_Desktop/) is the current desktop runtime. On macOS, open `Start_on_Mac.command` in that folder. The first launch installs dependencies and model weights.

## Earlier visual localization module

[`visual_localization/`](visual_localization/) contains the v1.4 local visual localization application, including its Python package, web interface, tests, dependency files, launch scripts, and documentation.

From the repository root, start it with:

```bash
cd visual_localization
bash run_web.command
```

See the [module README](visual_localization/README.md) for setup and usage, and the [reference-data guide](visual_localization/docs/WEB_UPLOAD.md) for supported imports.

Once dependencies and enhanced-matching weights have been downloaded, the app can be started without running installation again:

```bash
cd visual_localization
.venv/bin/python -m wifi_localization web --output outputs/web
```

Models, reference photos, generated databases, caches, and experiment outputs are supplied or created locally and are not included in this repository.
