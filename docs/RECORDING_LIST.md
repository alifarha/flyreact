# Videos to record

The agreed list of famous videos for the "Videos" group in the viewer. Nothing is downloaded: each video plays in a
browser tab, live mode watches the tab, and only the simulated reaction is saved (no picture, no sound).

Sharing a browser tab needs a click in Chrome's own "choose what to share" window, so this cannot be scripted. Each
video takes about a minute.

## How to record one

1. Start the viewer (`python3 flyreact.py view`) and open http://localhost:8765 in Chrome.
2. Open the video in another Chrome tab. Pause it a few seconds before the moment you want, and close any advert.
3. In the viewer: **Show it your own** → **A tab or window** → pick the video's tab → Share.
4. Go to the video's tab and press play, then come back to the viewer. Chrome keeps the shared tab running.
5. Press **Record 20 s** and type the name from the "Type this name" column. Wait for the 20 seconds to finish.
   A small `.flyreact.json` file lands in Downloads.
6. When you have done as many as you want, run this once:

```bash
python3 pipeline/import_recording.py --all
```

Every recording goes into the viewer with its title, description and Fly Score. Recording a video again replaces
its earlier take. To take one out: `python3 pipeline/import_recording.py --remove <clip id>`.

Tips: make the video large in its tab (theatre mode is enough), since the fly's eye is only 40 × 30 facets. Leave
the viewer tab visible while it records; a hidden tab slows the simulation down.

## First batch

| # | Video | Type this name | Where | What to record |
|---|---|---|---|---|
| 1 | Obama swats a fly | `obama` | [youtube.com/watch?v=DFjABTzRVtE](https://www.youtube.com/watch?v=DFjABTzRVtE) | Start a few seconds before the swat. |
| 2 | The Rickroll | `rickroll` | [youtube.com/watch?v=dQw4w9WgXcQ](https://www.youtube.com/watch?v=dQw4w9WgXcQ) | The first chorus, with the dancing. |
| 3 | Dramatic Chipmunk | `dramatic chipmunk` | [youtube.com/watch?v=mfhBM_Yay6w](https://www.youtube.com/watch?v=mfhBM_Yay6w) | It is only 5 s long: set it to loop, or replay it during the 20 s. |
| 4 | Jump to hyperspace | `hyperspace` | [youtube.com/watch?v=QwR_5b_dLKo](https://www.youtube.com/watch?v=QwR_5b_dLKo) | Official Star Wars channel, cockpit view. Pick a stretch with the streaking stars. A fan-made tunnel version: https://www.youtube.com/watch?v=u_249JpBPsw |
| 5 | A jump scare | `jump scare` | search: "scary maze game original" | Start about 10 s before the scare. |
| 6 | Bouncing DVD logo | `dvd` | [youtube.com/watch?v=DXQ9sCpRwkw](https://www.youtube.com/watch?v=DXQ9sCpRwkw) | Any 20 s. |
| 7 | Bob Ross paints | `bob ross` | [youtube.com/@bobross_thejoyofpainting](https://www.youtube.com/@bobross_thejoyofpainting) | Any episode, while he is painting. |

## More from the list

| # | Video | Type this name | Where | What to record |
|---|---|---|---|---|
| 8 | Mr. Miyagi catches a fly | `karate kid` | [youtube.com/watch?v=YeLuUyAl6kY](https://www.youtube.com/watch?v=YeLuUyAl6kY) |  |
| 9 | Breaking Bad, "Fly" | `breaking bad` | [youtube.com/watch?v=fHPFfqZjuDU](https://www.youtube.com/watch?v=fHPFfqZjuDU) |  |
| 10 | Chameleon tongue | `chameleon` | [youtube.com/watch?v=nKEpv7l5eJA](https://www.youtube.com/watch?v=nKEpv7l5eJA) |  |
| 11 | Nyan Cat | `nyan cat` | search: "Nyan Cat original" |  |
| 12 | Harlem Shake | `harlem shake` | [youtube.com/watch?v=4hpEnLtqUDg](https://www.youtube.com/watch?v=4hpEnLtqUDg) |  |
| 13 | Gangnam Style | `gangnam style` | [youtube.com/watch?v=9bZkp7q19f0](https://www.youtube.com/watch?v=9bZkp7q19f0) |  |
| 14 | Baby Shark | `baby shark` | [youtube.com/watch?v=XqZsoesa55w](https://www.youtube.com/watch?v=XqZsoesa55w) |  |
| 15 | Death Star trench run | `trench run` | [youtube.com/watch?v=YGvxxIN8jFk](https://www.youtube.com/watch?v=YGvxxIN8jFk) | Fan upload; check it is the scene you want. |
| 16 | 2001: the Stargate | `2001` | [youtube.com/watch?v=iWrSeqGrtSA](https://www.youtube.com/watch?v=iWrSeqGrtSA) |  |
| 17 | Roller coaster, front seat | `roller coaster` | [youtube.com/watch?v=JyQ-6jvWm7g](https://www.youtube.com/watch?v=JyQ-6jvWm7g) |  |
| 18 | Star Wars opening crawl | `opening crawl` | search: "Star Wars A New Hope opening crawl" |  |
| 19 | Venus flytrap | `venus flytrap` | search: "Venus flytrap catches fly time lapse" |  |
| 20 | Fly swatter | `fly swatter` | search: "fly swatter slow motion" |  |

## About the links

The links were checked on 2026-12-13 to exist and to carry a matching title. Nobody watched them, so check each one
plays what its title says. Two links from the earlier list were dropped: one Dramatic Chipmunk upload is gone, and
the "Nyan Cat" link pointed to a different video. Fan uploads of film scenes get taken down often; any upload of the
same scene works.

## What is and is not kept

- Kept, and shipped in the repository: the title, the Fly Score, and the simulated spikes.
- Never kept: the video's picture or sound, on this Mac or in the repository.
- Posting someone else's video next to the brain (for example a side-by-side screen recording) is a separate
  decision about that video's rights, and is yours to make.
