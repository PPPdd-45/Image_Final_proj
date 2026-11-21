"""Real-time facial emotion demo: webcam (or a video file) -> MediaPipe -> HSEmotion enet_b0_8_va_mtl.

    python demo.py                      # webcam 0, window (q / Esc to quit)
    python demo.py --camera 1           # another webcam
    python demo.py --video clip.mp4     # a video file
    python demo.py --video clip.mp4 --no-window --csv out.csv   # headless: per-frame results to CSV

The window shows the face crop box, the smoothed label, the 7 class probabilities, valence / arousal and timings.
"""
import emotion  # noqa: F401  (imports onnxruntime before cv2 / mediapipe)

import argparse
import csv
import time

import cv2
import numpy

from emotion import EMOTIONS, EmotionPipeline

COLORS = {"anger": (60, 60, 230), "disgust": (60, 160, 60), "fear": (180, 80, 160), "happiness": (40, 200, 240),
          "neutral": (180, 180, 180), "sadness": (200, 120, 40), "surprise": (40, 140, 250)}  # BGR


def draw(frame, r, fps):
    if not r.detected:
        cv2.putText(frame, "no face", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return
    cx, cy, side = r.box
    color = COLORS[r.label]
    p0, p1 = (int(cx - side / 2), int(cy - side / 2)), (int(cx + side / 2), int(cy + side / 2))
    cv2.rectangle(frame, p0, p1, color, 2)
    cv2.putText(frame, "%s %.0f%%" % (r.label, 100 * r.smoothed[EMOTIONS.index(r.label)]), (p0[0], p0[1] - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
    x0, y0 = 10, 20
    cv2.rectangle(frame, (0, 0), (250, 30 + 22 * len(EMOTIONS) + 70), (0, 0, 0), -1)
    for i, e in enumerate(EMOTIONS):
        y = y0 + 22 * i
        cv2.putText(frame, e, (x0, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
        cv2.rectangle(frame, (x0 + 85, y), (x0 + 85 + int(140 * r.smoothed[i]), y + 14), COLORS[e], -1)
    y = y0 + 22 * len(EMOTIONS) + 10
    cv2.putText(frame, "valence %+.2f  arousal %+.2f" % (r.valence, r.arousal), (x0, y),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1)
    cv2.putText(frame, "%.0f fps | mediapipe %.1f ms | emotion %.1f ms" % (fps, r.ms["mediapipe"], r.ms["emotion"]),
                (x0, y + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--video")
    parser.add_argument("--no-window", action="store_true")
    parser.add_argument("--csv")
    parser.add_argument("--mirror", action="store_true", help="flip the webcam image horizontally")
    args = parser.parse_args()

    cap = cv2.VideoCapture(args.video if args.video else args.camera)
    if not cap.isOpened():
        raise SystemExit("cannot open %s" % (args.video or "camera %d" % args.camera))
    video_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    pipeline = EmotionPipeline()
    print("ONNX Runtime providers:", pipeline.recognizer.providers())
    writer, out = None, None
    if args.csv:
        out = open(args.csv, "w", newline="")
        writer = csv.writer(out)
        writer.writerow(["frame", "t", "detected", "label", "valence", "arousal"] + ["p_" + e for e in EMOTIONS]
                        + ["ms_mediapipe", "ms_emotion"])
    n, fps, t_last = 0, 0.0, time.perf_counter()
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if args.mirror:
                bgr = cv2.flip(bgr, 1)
            t = n / video_fps if args.video else None  # video: frame time; webcam: wall clock
            r = pipeline.process(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), t)
            now = time.perf_counter()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-6) if n else 0.0
            t_last = now
            if writer:
                writer.writerow([n, "%.3f" % (n / video_fps), int(r.detected), r.label or "",
                                 "%.3f" % r.valence, "%.3f" % r.arousal]
                                + ["%.4f" % v for v in (r.smoothed if r.detected else numpy.full(7, numpy.nan))]
                                + ["%.2f" % r.ms.get("mediapipe", 0), "%.2f" % r.ms.get("emotion", 0)])
            if not args.no_window:
                draw(bgr, r, fps)
                cv2.imshow("emotion (q to quit)", bgr)
                if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                    break
            n += 1
    finally:
        cap.release()
        pipeline.close()
        if out:
            out.close()
        cv2.destroyAllWindows()
    print("frames:", n)


if __name__ == "__main__":
    main()
