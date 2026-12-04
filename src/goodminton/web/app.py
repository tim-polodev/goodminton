"""FastAPI local web UI backend for interactive & automatic court calibration."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from goodminton.calibration.auto_detect import auto_detect_court
from goodminton.calibration.court_model import (
    COURT_KEYPOINTS_3D,
    COURT_LINES_3D,
    NET_LINES_3D,
)
from goodminton.calibration.geometry import get_projected_wireframe, solve_calibration
from goodminton.core.types import CalibrationData
from goodminton.video.reader import extract_median_frame, probe_video

_STATIC_DIR = Path(__file__).parent / "static"


class SolveRequest(BaseModel):
    keypoints_2d: dict[str, tuple[float, float]] = Field(default_factory=dict)
    method: str = "manual"
    optimize_intrinsics: bool = True


class CalibrationAppState:
    def __init__(
        self,
        video_path: str | Path,
        output_path: str | Path,
        median_frame: np.ndarray | None = None,
    ) -> None:
        self.video_path = Path(video_path)
        self.output_path = Path(output_path)
        self._median_frame: np.ndarray | None = median_frame
        self._frame_jpeg: bytes | None = None
        self.calibration: CalibrationData | None = None
        if self.output_path.exists():
            try:
                self.calibration = CalibrationData.model_validate_json(
                    self.output_path.read_text()
                )
            except Exception:
                self.calibration = None

    def get_median_frame(self) -> np.ndarray:
        if self._median_frame is None:
            meta = probe_video(self.video_path)
            self._median_frame = extract_median_frame(
                self.video_path, num_samples=15, metadata=meta
            )
        return self._median_frame

    def get_frame_jpeg(self) -> bytes:
        if self._frame_jpeg is None:
            frame = self.get_median_frame()
            ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
            if not ok:
                raise RuntimeError("Failed to encode median frame as JPEG")
            self._frame_jpeg = buf.tobytes()
        return self._frame_jpeg


def create_calibration_app(
    video_path: str | Path,
    output_path: str | Path = "outputs/calibration.json",
    median_frame: np.ndarray | None = None,
) -> FastAPI:
    """Create a FastAPI app for interactive court calibration."""
    app = FastAPI(title="Goodminton Court Calibration UI", version="0.1.0")
    state = CalibrationAppState(video_path, output_path, median_frame=median_frame)

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        html_path = _STATIC_DIR / "index.html"
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.get("/api/info")
    def get_info() -> dict:
        frame = state.get_median_frame()
        h, w = frame.shape[:2]
        wireframe = (
            get_projected_wireframe(state.calibration)
            if state.calibration is not None
            else None
        )
        return {
            "video_path": str(state.video_path),
            "output_path": str(state.output_path),
            "width": w,
            "height": h,
            "court_keypoints_3d": COURT_KEYPOINTS_3D,
            "court_lines_3d": COURT_LINES_3D,
            "net_lines_3d": NET_LINES_3D,
            "calibration": state.calibration.model_dump() if state.calibration else None,
            "wireframe": wireframe,
        }

    @app.get("/api/frame")
    def get_frame() -> Response:
        return Response(content=state.get_frame_jpeg(), media_type="image/jpeg")

    @app.post("/api/auto-calibrate")
    def run_auto_calibrate() -> dict:
        frame = state.get_median_frame()
        kps, cal, diag = auto_detect_court(frame)
        if cal is not None:
            state.calibration = cal
        return {
            "keypoints_2d": kps,
            "calibration": cal.model_dump() if cal else None,
            "wireframe": get_projected_wireframe(cal) if cal else None,
            "diagnostics": diag,
        }

    @app.post("/api/solve")
    def solve(req: SolveRequest) -> dict:
        frame = state.get_median_frame()
        h, w = frame.shape[:2]
        try:
            cal = solve_calibration(
                req.keypoints_2d,
                (w, h),
                method=req.method,
                optimize_intrinsics=req.optimize_intrinsics,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        state.calibration = cal
        return {
            "calibration": cal.model_dump(),
            "wireframe": get_projected_wireframe(cal),
        }

    @app.post("/api/save")
    def save(req: SolveRequest | None = None) -> dict:
        if req is not None and len(req.keypoints_2d) >= 6:
            frame = state.get_median_frame()
            h, w = frame.shape[:2]
            state.calibration = solve_calibration(
                req.keypoints_2d,
                (w, h),
                method=req.method,
                optimize_intrinsics=req.optimize_intrinsics,
            )
        if state.calibration is None:
            raise HTTPException(
                status_code=400,
                detail="No valid calibration to save (place at least 6 keypoints first).",
            )
        state.output_path.parent.mkdir(parents=True, exist_ok=True)
        state.output_path.write_text(state.calibration.model_dump_json(indent=2))
        return {
            "saved": True,
            "output_path": str(state.output_path),
            "reprojection_error_px": state.calibration.reprojection_error_px,
        }

    return app
