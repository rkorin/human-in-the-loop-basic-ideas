from __future__ import annotations

from project_paths import ProjectPaths


class UnetBackgroundService:
    @classmethod
    def set_foreground_busy(cls, is_busy: bool) -> None:
        flag_path = ProjectPaths.foreground_busy_flag_path()
        if is_busy:
            flag_path.write_text("busy", encoding="utf-8")
            return
        if flag_path.exists():
            flag_path.unlink()

    @classmethod
    def is_foreground_busy(cls) -> bool:
        return ProjectPaths.foreground_busy_flag_path().exists()
