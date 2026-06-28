from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from app_logging import get_logger
from project_paths import ProjectPaths
from unet_background_service import UnetBackgroundService
from unet_sample_slicer_service import UnetSampleSlicerService
from unet_settings import UnetSettingsService
from unet_training_service import UnetTrainingService

LOGGER = get_logger()


def launch_retrain_console(preset_key: str) -> None:
    script_path = Path(__file__).resolve()
    command = [sys.executable, str(script_path), "retrain", "--preset", preset_key]
    subprocess.Popen(command, cwd=str(script_path.parent), creationflags=subprocess.CREATE_NEW_CONSOLE)


def _progress(current: int, total: int, text: str) -> None:
    print(f"[{current}/{total}] {text}", flush=True)


def _detail(text: str) -> None:
    print(f"  {text}", flush=True)


def _run_retrain(preset_key: str) -> int:
    settings = UnetSettingsService.load_settings()
    UnetBackgroundService.set_foreground_busy(True)
    try:
        print(f"Starting export + retrain with preset={preset_key}", flush=True)
        print(
            f"Slicer settings: slide_size={settings.slide_size} slice_step={settings.slice_step} "
            f"no_yes_ratio={settings.no_yes_ratio} "
            f"train_percent={settings.train_percent} separate_test={settings.separate_test}",
            flush=True,
        )
        export_result = UnetSampleSlicerService.export_all_annotated(
            ProjectPaths.rgb_tif_files(),
            slide_size=settings.slide_size,
            slice_step=settings.slice_step,
            no_yes_ratio=settings.no_yes_ratio,
            train_percent=settings.train_percent,
            separate_test=settings.separate_test,
            progress_callback=_detail,
        )
        print(
            f"Export complete. triplets={export_result.exported_triplets} "
            f"skipped={export_result.skipped_crops} duplicates={export_result.duplicate_triplets} "
            f"manifest={export_result.manifest_path.name}",
            flush=True,
        )
        result = UnetTrainingService.retrain_from_exported_slides(
            preset_key,
            progress_callback=_progress,
            detail_callback=_detail,
        )
        print(
            "Retraining complete. "
            f"Model size={result.model_size}. "
            f"YES/NO={result.positive_count}/{result.negative_count}. "
            f"Train/val={result.train_count}/{result.val_count}. "
            f"Best epoch={result.best_epoch}. "
            f"Val acc={result.accuracy * 100.0:.1f}%. "
            f"Val IoU={result.val_iou:.4f}. "
            f"Val Dice={result.val_dice:.4f}. "
            f"Test IoU={result.test_iou:.4f}. "
            f"Test Dice={result.test_dice:.4f}",
            flush=True,
        )
        print("Retraining finished. Per-image proposal caches will be rebuilt on demand when images are opened.", flush=True)
        print(f"Runtime device: {UnetTrainingService.runtime_device_name()}", flush=True)
        return 0
    except Exception:
        LOGGER.exception("Console retrain failed for preset=%s", preset_key)
        print("Export or retraining failed. See log file for details.", flush=True)
        return 1
    finally:
        UnetBackgroundService.set_foreground_busy(False)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    retrain_parser = subparsers.add_parser("retrain")
    retrain_parser.add_argument("--preset", required=True)

    args = parser.parse_args(argv)
    if args.command == "retrain":
        exit_code = _run_retrain(str(args.preset))
        print("Press Enter to close...", flush=True)
        try:
            input()
        except EOFError:
            pass
        return exit_code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
