# Visual Localization for Indoor Wi-Fi Mapping

**UCLA ECE M202A · Project P14 · Fall 2026**

Thomas Fang, Jeffrey Lu, and Yirui Wang

A student choosing a desk needs to see how Wi-Fi varies across a room. Our Go2 survey records signal strength along its route. RoomLocate estimates where a photo was taken in the scan. The iPhone app uses that pose to show a floor heatmap as the user walks and an estimate when they tap a location.

[Final report, figures, and demos](https://thomasf989.github.io/M202A_Project/) · [Reproduction instructions](REPRODUCING.md) · [Team contributions](CONTRIBUTIONS.md)

## Findings and current state

- **Desktop photo localization.** The indexed search reduced median query time from **19.7 s to 2.3 s** on the same Linux CPU and 22 held-out Polycam photos. The number within 10 cm and 5° of the exported pose rose from 13 to 16. Polycam poses provide a scan-based reference.
- **Robot survey and replay.** The later physical route recorded a **28 dB** RSSI spread. Combining both lab routes increased covered readings from **567 to 595 of 603** in a blocked replay. Visual pose acceptance rose from 6 to 9 of 16 held-out robot photos.
- **iPhone demo.** The app demonstrates offline alignment, AR walking, Camera and 3D Map views, and tap-to-read survey estimates in the lab. The source, compiled models, and registered lab bundle are included. Repeated standing-height accuracy, alignment drift, and performance in new rooms still need independent measurement. RSSI estimates describe the surveyed access point and time.

## Where to start

| Path | Contents and entry point |
| --- | --- |
| [RoomLocate_Desktop/](RoomLocate_Desktop/) | Desktop app and report export. On macOS run `bash RoomLocate_Desktop/Start_on_Mac.command`. Follow the [Fire example](REPRODUCING.md#desktop-localization-on-a-public-room) for a held-out query. |
| [Go2_WiFi_Survey_Recorder/](Go2_WiFi_Survey_Recorder/) | Go2/Raspberry Pi recorder. `Start.command` starts the configured lab session. The [reproduction guide](REPRODUCING.md#go2-capture-and-hardware) also covers offline inspection. |
| [ios/WalkingBaseline/](ios/WalkingBaseline/) | Final iPhone source and [Xcode setup](ios/WalkingBaseline/README.md). The build embeds the lab scan, learned features, survey, and both Core ML models. |
| [tools/](tools/) and [visual_localization/](visual_localization/) | Room-preparation scripts, the earlier localization utilities they depend on, and `python3 tools/reproduce_report.py` to audit the reported metrics. |
| [rooms/](rooms/) and [artifacts/](artifacts/) | Data formats, download links, [saved measurements and outcomes](artifacts/replay/), and the [aggregate results](artifacts/evaluation-summary.csv). |
| [index.html](index.html), [assets/](assets/), and [milestones/](milestones/) | GitHub Pages final report, figures and videos, and the archived proposal. |
| [slides/](slides/) | Midterm and final decks in PDF and editable PowerPoint formats. |

## Presentation archive

| Presentation | PDF | Editable source |
| --- | --- | --- |
| Midterm checkpoint · November 12, 2026 | [PDF](slides/midterm-checkpoint.pdf) | [PPTX](slides/midterm-checkpoint.pptx) |
| Final presentation · December 2026 | [PDF](slides/final-presentation.pdf) | [PPTX](slides/final-presentation.pptx) |

For sources, licenses, unavailable inputs, and which checks require physical hardware, see [REPRODUCING.md](REPRODUCING.md).
