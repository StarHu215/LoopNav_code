"""Utilities for writing visualization image sequences to video files."""
import os
import cv2
import numpy as np
import matplotlib.pyplot as plt
from typing import Optional
import logging


class VideoWriter:
    """Write video frames incrementally to an output file."""

    def __init__(
        self,
        output_path: str,
        fps: int = 10,
        width: Optional[int] = None,
        height: Optional[int] = None,
        fourcc: str = "mp4v",
    ):
        """Initialize the video writer.

        Args:
            output_path: Output video path.
            fps: Output frame rate.
            width: Video width, inferred from the first frame when omitted.
            height: Video height, inferred from the first frame when omitted.
            fourcc: Video codec identifier, such as ``mp4v``, ``XVID``, or
                ``H264``.
        """
        self.output_path = output_path
        self.fps = fps
        self.width = width
        self.height = height
        self.fourcc = fourcc
        
        # Ensure that the output directory exists.
        os.makedirs(os.path.dirname(output_path), exist_ok=True)

        # Delay writer initialization until the frame dimensions are known.
        self.writer: Optional[cv2.VideoWriter] = None
        self.frame_count = 0

    def _init_writer(self, width: int, height: int):
        """Initialize the underlying OpenCV video writer."""
        if self.writer is not None:
            return

        fourcc_code = cv2.VideoWriter_fourcc(*self.fourcc)
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc_code, self.fps, (width, height)
        )
        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open video writer for {self.output_path}")
        self.width = width
        self.height = height
        logging.info(
            f"Video writer initialized: {self.output_path}, "
            f"size: {width}x{height}, fps: {self.fps}"
        )

    def write_frame_from_fig(self, fig):
        """Write one frame from a Matplotlib figure.

        Args:
            fig: Matplotlib figure to render.
        """
        # Convert the figure to an RGB NumPy array.
        fig.canvas.draw()
        buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
        buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))

        # Delegate RGB-to-BGR conversion to write_frame.
        self.write_frame(buf)

    def write_frame(self, frame: np.ndarray):
        """Write one image frame.

        Args:
            frame: RGB or BGR NumPy array with shape ``(height, width, 3)``.
        """
        # Convert the frame to uint8 when necessary.
        if frame.dtype != np.uint8:
            frame = (
                (frame * 255).astype(np.uint8)
                if frame.max() <= 1.0
                else frame.astype(np.uint8)
            )

        # Preserve the original channel order until the final OpenCV conversion.
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            # Matplotlib outputs RGB arrays, while OpenCV expects BGR arrays.
            if frame.max() > 1.0:
                pass

        height, width = frame.shape[:2]

        # Initialize the writer when the first frame arrives.
        if self.writer is None:
            self._init_writer(width, height)
        elif width != self.width or height != self.height:
            # Reinitialize the writer when frame dimensions change.
            logging.warning(
                f"Frame size mismatch: expected {self.width}x{self.height}, got {width}x{height}. "
                f"Reinitializing video writer."
            )
            self.release()
            self._init_writer(width, height)

        # Convert three-channel RGB input to the BGR format required by OpenCV.
        if len(frame.shape) == 3 and frame.shape[2] == 3:
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        else:
            frame_bgr = frame

        self.writer.write(frame_bgr)
        self.frame_count += 1

    def write_frame_from_file(self, image_path: str):
        """Write one frame loaded from an image file.

        Args:
            image_path: Source image path.
        """
        frame = cv2.imread(image_path)
        if frame is None:
            logging.warning(f"Failed to read image: {image_path}")
            return
        self.write_frame(frame)

    def release(self):
        """Release video-writer resources."""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
            logging.info(
                f"Video writer released. Total frames: {self.frame_count}, "
                f"saved to: {self.output_path}"
            )

    def __enter__(self):
        """Enter the context manager."""
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        """Exit the context manager and release resources."""
        self.release()

    def __del__(self):
        """Release resources during object destruction."""
        self.release()


def fig_to_array(fig) -> np.ndarray:
    """Convert a Matplotlib figure to an RGB NumPy array.

    Args:
        fig: Matplotlib figure to render.

    Returns:
        RGB uint8 array with shape ``(height, width, 3)``.
    """
    fig.canvas.draw()
    buf = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    buf = buf.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    return buf
