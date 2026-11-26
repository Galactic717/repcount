"""Video loop: YOLO pose with ByteTrack, one rep counter per tracked person."""

import math
import time
from dataclasses import dataclass, field

import cv2
import numpy as np
from ultralytics import YOLO

from .counter import RepCounter
from .exercises import EXERCISES
from .geometry import pick_angle


@dataclass
class Person:
    counter: RepCounter
    seen: int = 0  # frames where the joint angle could be measured
    angles: dict = field(default_factory=dict)  # frame index -> angle


@dataclass
class Result:
    frames: int
    fps: float  # frames per second of the source video
    seconds: float  # wall time of the whole loop: decode, model, tracking, counting, drawing, encode
    model_ms: float  # mean model time per frame: preprocess + inference + postprocess
    people: dict  # track id -> Person
    main_id: int | None  # the person seen on the most frames; their count is the answer

    @property
    def reps(self) -> int:
        return self.people[self.main_id].counter.count if self.main_id is not None else 0

    @property
    def rep_times(self) -> list:
        if self.main_id is None:
            return []
        return [f / self.fps for f in self.people[self.main_id].counter.rep_frames]


def run(video, exercise="squat", model="yolo26s-pose.pt", device="cpu", out=None, imgsz=640):
    ex = EXERCISES[exercise]
    yolo = YOLO(model)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise FileNotFoundError(f"cannot open video: {video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    size = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, size) if out else None

    # One untimed call first, so CUDA start-up and weight loading are not counted as FPS.
    yolo.predict(np.zeros((size[1], size[0], 3), np.uint8), device=device, imgsz=imgsz, verbose=False)

    people, model_ms, n = {}, 0.0, 0
    start = time.perf_counter()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        # persist=True keeps ByteTrack state between calls, so ids carry over frames
        r = yolo.track(frame, persist=True, tracker="bytetrack.yaml", device=device, imgsz=imgsz, verbose=False)[0]
        model_ms += sum(r.speed.values())
        if r.boxes.id is not None:
            for tid, kpts in zip(r.boxes.id.int().tolist(), r.keypoints.data.cpu().numpy(), strict=True):
                person = people.setdefault(tid, Person(RepCounter(ex.down_below, ex.up_above)))
                angle = pick_angle(kpts, ex.sides)
                person.counter.update(n, angle)
                if not math.isnan(angle):
                    person.seen += 1
                    person.angles[n] = angle
        if writer:
            writer.write(draw(r, people, n, ex))
        n += 1
    seconds = time.perf_counter() - start
    cap.release()
    if writer:
        writer.release()

    main_id = max(people, key=lambda t: people[t].seen) if people else None
    return Result(n, fps, seconds, model_ms / max(n, 1), people, main_id)


def draw(r, people, frame, ex):
    """Skeleton and boxes from Ultralytics, plus the rep count and joint angle per person."""
    img = r.plot(conf=False)
    if r.boxes.id is None:
        return img
    for tid, (x1, y1, _, _) in zip(r.boxes.id.int().tolist(), r.boxes.xyxy.int().tolist(), strict=True):
        person = people[tid]
        text = f"{ex.name}: {person.counter.count}"
        if frame in person.angles:
            text += f"  {ex.joint} {person.angles[frame]:.0f} deg"
        org = (x1 + 4, max(y1 + 28, 28))
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return img
