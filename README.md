# Visual Localization for Indoor Wi-Fi Mapping

UCLA ECE M202A · Project P14 · Fall 2026

**Team:** Thomas Fang, Jeffrey Lu, Yirui Wang.

The [final project web report](https://thomasf989.github.io/M202A_Project/) describes the completed robot survey, photo localization, and offline iPhone workflow for UCLA ECE M202A Project P14. See the [reproduction guide](https://thomasf989.github.io/M202A_Project/reproduction.html) and [aggregate evaluation results](artifacts/evaluation-summary.csv).

| Presentation | PDF | Editable source |
| --- | --- | --- |
| Midterm checkpoint · November 12, 2026 | [PDF](slides/midterm-checkpoint.pdf) | [PPTX](slides/midterm-checkpoint.pptx) |
| Final presentation · December 2026 | [PDF](slides/final-presentation.pdf) | [PPTX](slides/final-presentation.pptx) |

## RoomLocate Desktop 11.26.1

[RoomLocate_Desktop](RoomLocate_Desktop/) contains the desktop localization app. On macOS, install Python 3.11 or 3.12, then open `RoomLocate_Desktop/Start_on_Mac.command`. The first launch downloads dependencies and model weights.

See the [application README](RoomLocate_Desktop/README.md) and [reference-data guide](RoomLocate_Desktop/docs/WEB_UPLOAD.md).

## Go2 Wi-Fi Survey Recorder

[Go2_WiFi_Survey_Recorder](Go2_WiFi_Survey_Recorder/) contains the English macOS survey recorder for the Unitree Go2 and Raspberry Pi. With Python 3.9 or later installed, open `Go2_WiFi_Survey_Recorder/Start.command`. See the [recorder setup instructions](Go2_WiFi_Survey_Recorder/README.txt) for hardware and network requirements. Live collection requires the configured lab backend.

## Room datasets

[rooms](rooms/) provides download and import instructions for the recorded Go2 lab survey, the 7-Scenes Fire training and test sequences, and the ready-to-import Fire model and reference-data package. Large files remain on Google Drive or GitHub Releases.

## iPhone and other artifacts

- [iPhone baseline and setup](https://github.com/thomasf989/M202A_Project/blob/bb6228d48c969f91847270a87cfc11b0a6ced1cb/ios/WalkingBaseline/README.md)
- [Experimental results](artifacts/), [website media](assets/), [proposal](milestones/), and [presentation archive](slides/).
- See the [final report](https://thomasf989.github.io/M202A_Project/#results) for findings, limitations, and evaluation conditions and the [team section](https://thomasf989.github.io/M202A_Project/#team) for individual contributions.
