# repcount

[![CI](https://github.com/Galactic717/repcount/actions/workflows/ci.yml/badge.svg)](https://github.com/Galactic717/repcount/actions/workflows/ci.yml)

Counts squats and push-ups in a video. YOLO26 pose finds 17 body keypoints for every person,
ByteTrack keeps the same ID on each person from frame to frame, and a small state machine counts
reps from the knee or elbow angle. It can also write an annotated video.

![Two annotated frames: skeleton, track id, rep count and knee angle at the bottom of a squat and after standing up](docs/frame.jpg)

