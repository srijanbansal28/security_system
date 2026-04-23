# detect_image.py
"""
Single-Image Threat Detection
==============================
Run the fire, weapon, and person detectors on a single image file.

Usage:
    python detect_image.py --image path/to/photo.jpg
    python detect_image.py --image photo.jpg --save output.jpg
    python detect_image.py --image photo.jpg --no-display   # headless

Press any key to close the display window.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml
from ultralytics import YOLO

from utils.logger import get_logger
from utils.visualizer import Visualizer, COLORS

logger = get_logger("detect_image")


def load_config(config_path: str) -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def detect_on_image(
    image_path: str,
    cfg: dict,
    device: torch.device,
    save_path: str | None = None,
    show: bool = True,
) -> np.ndarray:
    """
    Run all detectors on a single image and return the annotated frame.
    """
    half = device.type == "cuda"
    vis = Visualizer()

    # ── Load image ────────────────────────────────────────────────────────────
    image = cv2.imread(image_path)
    if image is None:
        logger.error("Cannot read image: %s", image_path)
        sys.exit(1)

    h, w = image.shape[:2]
    logger.info("Image loaded: %s (%dx%d)", image_path, w, h)
    annotated = image.copy()

    # ── Person detection ──────────────────────────────────────────────────────
    cfg_p = cfg["models"]["person"]
    logger.info("Running person detector...")
    person_model = YOLO(cfg_p["weights"])
    person_results = person_model(
        image,
        conf=cfg_p["conf_threshold"],
        iou=cfg_p["iou_threshold"],
        classes=[cfg_p["person_class_id"]],
        imgsz=cfg_p["img_size"],
        device=device,
        half=half,
        verbose=False,
    )
    persons = []
    if person_results and person_results[0].boxes is not None:
        for box in person_results[0].boxes:
            persons.append({
                "bbox": tuple(box.xyxy[0].cpu().numpy().tolist()),
                "confidence": float(box.conf.item()),
                "label": "person",
            })
    logger.info("  Persons detected: %d", len(persons))

    # ── Fire / Smoke detection ────────────────────────────────────────────────
    fire_dets = []
    cfg_f = cfg["models"]["fire"]
    fire_weights = cfg_f["weights"]
    if os.path.exists(fire_weights):
        logger.info("Running fire/smoke detector...")
        fire_model = YOLO(fire_weights)
        fire_results = fire_model(
            image,
            conf=cfg_f["conf_threshold"],
            iou=cfg_f["iou_threshold"],
            imgsz=cfg_f["img_size"],
            device=device,
            half=half,
            verbose=False,
        )
        if fire_results and fire_results[0].boxes is not None:
            for box in fire_results[0].boxes:
                cls_id = int(box.cls.item())
                cls_name = cfg_f["classes"][cls_id] if cls_id < len(cfg_f["classes"]) else "fire"
                fire_dets.append({
                    "bbox": tuple(box.xyxy[0].cpu().numpy().tolist()),
                    "confidence": float(box.conf.item()),
                    "label": cls_name,
                })
        logger.info("  Fire/smoke detections: %d", len(fire_dets))
    else:
        logger.warning("Fire model weights not found: %s — skipping.", fire_weights)

    # ── Weapon detection ──────────────────────────────────────────────────────
    weapon_dets = []
    cfg_w = cfg["models"]["weapon"]
    weapon_weights = cfg_w["weights"]
    if os.path.exists(weapon_weights):
        logger.info("Running weapon detector...")
        weapon_model = YOLO(weapon_weights)
        weapon_results = weapon_model(
            image,
            conf=cfg_w["conf_threshold"],
            iou=cfg_w["iou_threshold"],
            imgsz=cfg_w["img_size"],
            device=device,
            half=half,
            verbose=False,
        )
        if weapon_results and weapon_results[0].boxes is not None:
            for box in weapon_results[0].boxes:
                cls_id = int(box.cls.item())
                cls_name = cfg_w["classes"][cls_id] if cls_id < len(cfg_w["classes"]) else "weapon"
                weapon_dets.append({
                    "bbox": tuple(box.xyxy[0].cpu().numpy().tolist()),
                    "confidence": float(box.conf.item()),
                    "label": cls_name,
                })
        logger.info("  Weapon detections: %d", len(weapon_dets))
    else:
        logger.warning("Weapon model weights not found: %s — skipping.", weapon_weights)

    # ── Draw annotations ──────────────────────────────────────────────────────
    for p in persons:
        vis.draw_box(annotated, p["bbox"], "person", p["confidence"], color=(0, 200, 255))

    for f in fire_dets:
        vis.draw_box(annotated, f["bbox"], f["label"], f["confidence"])

    for wd in weapon_dets:
        vis.draw_box(annotated, wd["bbox"], wd["label"], wd["confidence"])

    # Alert banner if threats found
    all_threats = fire_dets + weapon_dets
    if all_threats:
        labels = " | ".join(f'{t["label"].upper()} {t["confidence"]:.0%}' for t in all_threats[:4])
        vis.draw_alert_banner(annotated, labels)

    # Burn-in timestamp
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(
        annotated, ts, (10, h - 15),
        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1, cv2.LINE_AA,
    )

    # ── Summary ───────────────────────────────────────────────────────────────
    total = len(persons) + len(fire_dets) + len(weapon_dets)
    logger.info(
        "Detection complete — %d person(s), %d fire/smoke, %d weapon(s)  (%d total)",
        len(persons), len(fire_dets), len(weapon_dets), total,
    )

    # ── Save result ───────────────────────────────────────────────────────────
    if save_path is None:
        stem = Path(image_path).stem
        save_path = os.path.join("alerts", f"{stem}_detected.jpg")
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    cv2.imwrite(save_path, annotated)
    logger.info("Annotated image saved: %s", save_path)

    # ── Send email alert if threats detected ──────────────────────────────────
    email_cfg = cfg.get("alerts", {}).get("email", {})
    if all_threats and email_cfg.get("enabled", False):
        from utils.email_alert import EmailSender
        sender = EmailSender()
        for t in all_threats:
            threat_label = t["label"].upper()
            if threat_label in email_cfg.get("target_threats", []):
                sender.send_alert_async(threat_label, t["confidence"], save_path)
                logger.info("Email alert queued for %s", threat_label)

    # ── Display ───────────────────────────────────────────────────────────────
    if show:
        win = f"Detection Result — {os.path.basename(image_path)}"
        cv2.imshow(win, annotated)
        logger.info("Press any key to close the window.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return annotated


def main() -> None:
    parser = argparse.ArgumentParser(description="Run threat detection on a single image.")
    parser.add_argument(
        "--image", required=True, metavar="PATH",
        help="Path to the input image (jpg, png, etc.).",
    )
    parser.add_argument(
        "--save", default=None, metavar="PATH",
        help="Path to save the annotated result (default: alerts/<name>_detected.jpg).",
    )
    parser.add_argument(
        "--config", default="configs/detection_config.yaml",
        help="Path to detection config YAML.",
    )
    parser.add_argument(
        "--no-display", action="store_true",
        help="Don't open a window — just save the result.",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)

    device_cfg = cfg.get("device", "auto")
    if device_cfg == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(device_cfg)
    logger.info("Device: %s", device)

    detect_on_image(
        image_path=args.image,
        cfg=cfg,
        device=device,
        save_path=args.save,
        show=not args.no_display,
    )


if __name__ == "__main__":
    main()
