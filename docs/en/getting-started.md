# Getting started

Orpheus makes lyric videos from your audio, lyrics and still images. Everything on this page runs on your computer.
The full documentation is in Japanese. This page, the launch window, the editing pages, the workbench and the main command messages are available in English.

## Install

You need a source checkout, [uv](https://docs.astral.sh/uv/) 0.13.5 or later, and Python 3.11 to 3.13 with Tk. The first setup needs an internet connection.
On macOS, the `fx` parts need macOS 15 or later.

| System | Start |
| --- | --- |
| Windows | Open `Start-Orpheus.cmd` |
| macOS | Open `Start-Orpheus.command` |
| Linux | Run `sh Start-Orpheus.sh` in a terminal |

These scripts are not signed. If your system blocks one, keep its protection on and use the commands below.

## Choose English

Set `ORPHEUS_LANG` to `en` before you start. The default is Japanese.

```sh
# macOS and Linux
export ORPHEUS_LANG=en
```

```powershell
# PowerShell
$env:ORPHEUS_LANG = "en"
```

An editing page keeps the language it was made with. Results from `--response-json` stay in Japanese, so programs that read them see no change. Messages without a translation also appear in Japanese.

## Make the 12-second sample

```sh
uv sync --locked --extra fx
uv run --no-sync orpheus-mv song projects/first --demo --size 640x360
```

Play `projects/first/master.mp4`. Then open `projects/first/review.html`, choose a line, and move its start one frame with the + button.

`mv` is also the name of a file command on many systems, so this page uses `orpheus-mv`.

## Use your own song

```sh
uv run --no-sync orpheus-mv song projects/test --audio song.wav --lyrics lyrics.lrc --image one.png --image two.png
```

Lyrics can be an `.lrc` file with times, or a `.txt` file for a first preview. A `.txt` file gets evenly spaced provisional times.
Check the times by ear before you treat a video as finished.

## Edit without downloading files

```sh
uv run --no-sync orpheus-mv workbench projects
```

The workbench opens in your browser and listens only on this computer.

1. Under **Pages**, choose a page to edit. Edits are kept as numbered versions, and the original file never changes.
2. Under **Short preview of your edit**, set a few seconds and render the newest version.
3. Under **Commands**, run the other tools. You can stop a job under **Jobs**.

## When it does not start

| Number | Meaning | What to do |
| --- | --- | --- |
| `ORP-01` | uv, or a usable Python, was not found | Install uv, open a new terminal, and start again |
| `ORP-02` | The setup did not finish | Check the connection, free space, write permission and the uv version |
| `ORP-03` | The window or FFmpeg did not work | Read the line above the number. Python needs Tk. If you set `ORPHEUS_FFMPEG`, check it |

You can move the folder. The next start repairs the environment, which may need a connection.
To see what works in your installation, run `uv run --no-sync orpheus-mv features`.

## What was checked

The commands and pages were tried with synthetic audio, lyrics and images on Windows. No native speaker has reviewed the English text.
