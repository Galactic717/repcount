# repcount

[![CI](https://github.com/Galactic717/repcount/actions/workflows/ci.yml/badge.svg)](https://github.com/Galactic717/repcount/actions/workflows/ci.yml)

Counts squats and push-ups in a video. YOLO26 pose finds 17 body keypoints for every person,
ByteTrack keeps the same ID on each person from frame to frame, and a small state machine counts
reps from the knee or elbow angle. It can also write an annotated video.

![Two annotated frames: skeleton, track id, rep count and knee angle at the bottom of a squat and after standing up](docs/frame.jpg)

<sub>Left: bottom of the second squat, knee at 38 degrees, count still 1. Right: standing again, count 2.
Frames from "Kettlebell Racked Squats (side view)" by Taco Fleur, CC BY-SA 4.0, with the program's annotations.</sub>

## Results

Four public clips, 20 reps labeled by hand (see [Test clips](#test-clips)). A counted rep is
correct if it falls within 1.5 s of a labeled one.

| pose model | counted | correct | extra | missed | clips exactly right |
| --- | ---: | ---: | ---: | ---: | ---: |
| yolo26s-pose (default) | 20 | 20 | 0 | 0 | 4 of 4 |
| yolo26n-pose | 17 | 17 | 0 | 3 | 3 of 4 |

Speed on the same 4,126 frames (640x480 and 1280x720 video, one frame at a time), Windows 11,
PyTorch 2.15 with CUDA 13.4, Ultralytics 8.4.219. The GPU had nothing else running during the test.

| pose model | device | FPS end to end | model time per frame |
| --- | --- | ---: | ---: |
| yolo26n-pose | RTX 5080 | 90.7 | 9.9 ms |
| yolo26s-pose | RTX 5080 | 90.3 | 9.9 ms |
| yolo26n-pose | Ryzen 7 7800X3D, 8 threads | 40.6 | 23.5 ms |
| yolo26s-pose | Ryzen 7 7800X3D, 8 threads | 20.6 | 47.2 ms |

End to end means reading the video, pose, tracking and counting (no annotated video written).
Model time is the Ultralytics preprocess, inference and postprocess. Raw results per clip are in
[results/](results/).

What the numbers say:

- The GPU is 2.2 times faster than the CPU with the nano model and 4.4 times with the small one.
- On the GPU both models take the same 9.9 ms. A forward pass on 8 frames takes as long as on one
  frame (13 ms either way), so at one frame per call the time goes to launching many small GPU
  kernels from Python, not to computation. Batching frames or a TensorRT export should help; I have
  not tried them yet.
- So on a GPU the small model costs nothing extra, which is why it is the default. On a CPU the nano
  model is twice as fast.

![Knee and elbow angle over time for each clip, nano model](docs/angles_nano.png)

The nano model missed 3 push-ups. Its elbow angle at the bottom is fine (52 to 62 degrees), but on
the dark silhouette it reads the straight arm in the plank as about 146 degrees, under the 150
threshold. The counter never sees the person come back up, so three reps merge with the one after them.
The small model reads the plank as about 167 degrees and counts all six
([plot](docs/angles.png)). Lowering the threshold to 140 would fix the nano model on this clip,
but that would be tuning on the test clips, so I left it as it was set.

Limits I know about:

- The angle is measured in 2D, so it depends on the camera. The clip filmed from behind still works
  because the camera is a little to the side. From straight in front or behind, a bending knee looks
  almost straight.
- 4 clips and 20 reps, one person per clip. This shows the method works on these clips; it is not
  a benchmark.

## How it works

1. **Pose.** `yolo26s-pose.pt` (or the smaller `yolo26n-pose.pt`) returns a box and 17 COCO keypoints (x, y, confidence) for each person.
2. **Tracking.** `model.track(frame, persist=True, tracker="bytetrack.yaml")` keeps the tracker state
   between frames, so each person keeps one ID. Every ID gets its own counter. The reported count
   belongs to the person whose angle was measured on the most frames.
3. **Angle.** Hip, knee and ankle for squats; shoulder, elbow and wrist for push-ups. The angle at the
   middle point comes from the dot product of the two segments. The program uses the body side whose
   three points the model is most sure about (all three at confidence 0.5 or higher), because from
   the side one leg or arm is usually hidden.
4. **Counting.** The angle goes through a median of the last 5 frames to remove single-frame jumps.
   Then a rep is up, down, up again: it starts when the angle drops below the lower threshold and is
   counted when it rises above the upper one. Nothing changes between the two thresholds, so noise
   around one of them cannot add reps. The state starts as unknown, so a video that begins at the
   bottom of a squat does not count half a rep.

   | exercise | angle | down below | up above |
   | --- | --- | ---: | ---: |
   | squat | knee | 100 | 150 |
   | push-up | elbow | 90 | 150 |

   The thresholds come from how these movements are usually judged and were fixed before any clip was run.
5. **Checking.** Each clip was labeled by hand from frame strips (2 to 4 frames per second) with the
   time of the bottom of every rep, before the counter was run on it. A counted rep matches a label
   if it is within 1.5 s, one to one. That way a missed rep and an extra rep cannot cancel out in
   the total.

## Run it

Python 3.11 or newer. For an NVIDIA GPU install a CUDA build of PyTorch first, then the package:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu134   # skip for CPU only
pip install -e ".[video]"
repcount squat_side.webm --exercise squat --out annotated.mp4
```

```text
6 squat reps (track id 1)
rep bottoms at: 5.7s, 13.0s, 21.4s, 29.1s, 37.1s, 45.5s
1524 frames in 19.6s: 77.8 FPS end to end, 10.1 ms model time per frame on 0
```

The pose weights download on the first run (24 MB for the small model, 8 MB for nano). Options:
`--exercise squat|pushup`, `--device cpu|0`, `--model yolo26n-pose.pt` (faster on a CPU),
`--imgsz 640`.

With Docker (CPU image; see the Dockerfile for a GPU build):

```bash
docker build -t repcount .
docker run --rm -v "$PWD:/work" repcount my_squats.mp4 --exercise squat --out annotated.mp4
```

Reproduce the numbers above:

```bash
pip install -e ".[video,dev]"
python scripts/get_clips.py            # 4 clips from Wikimedia Commons, about 20 MB
python scripts/evaluate.py --device 0                            # small model on the GPU
python scripts/evaluate.py --device cpu --model yolo26n-pose.pt  # any model, any device
python scripts/plot_angles.py results/yolo26n-pose_gpu.json docs/angles_nano.png
pytest
```

## Test clips

| file | reps | view | source | license |
| --- | ---: | --- | --- | --- |
| squat_side | 6 | side, silhouette against the sky | [Kettlebell Racked Squats (side view)](https://commons.wikimedia.org/wiki/File:Kettlebell_Racked_Squats_(side_view).webm), Taco Fleur | CC BY-SA 4.0 |
| squat_raise | 6 | side, gym, holds the bottom up to 2.5 s | [Squat and Frontal Raise](https://commons.wikimedia.org/wiki/File:Squat_and_Frontal_Raise.webm), Taco Fleur | CC BY-SA 4.0 |
| squat_demo | 2 | from behind, barbell, moving camera | [Squat - exercise demonstration video](https://commons.wikimedia.org/wiki/File:Squat_-_exercise_demonstration_video.webm), FitnessScape | CC BY 3.0 |
| pushup_interval | 6 | side, silhouette, long plank holds | [Interval Push-ups](https://commons.wikimedia.org/wiki/File:Interval_Push-ups.webm), Taco Fleur | CC BY-SA 4.0 |

The videos and model weights are not in this repository. `data/clips.json` has the download links and
the hand labels. `docs/frame.jpg` shows two frames of the first clip with annotations added and is shared
under CC BY-SA 4.0 like the clip.

## License

AGPL-3.0, because it uses [Ultralytics](https://github.com/ultralytics/ultralytics), which is AGPL-3.0.
