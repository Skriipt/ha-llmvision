import asyncio
import base64
import io
import logging
import os
import tempfile
import time
import uuid
from bisect import insort
from contextlib import suppress
from datetime import timedelta
from functools import partial
from urllib.parse import parse_qs, urlsplit

import numpy as np
from aiofile import async_open
from aiohttp import ClientError
from homeassistant.components.http.auth import async_sign_path
from homeassistant.components.media_player.browse_media import (
    async_process_play_media_url,
)
from homeassistant.components.media_source import (
    async_resolve_media,
    is_media_source_id,
)
from homeassistant.exceptions import HomeAssistantError, ServiceValidationError
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.network import get_url
from PIL import Image, UnidentifiedImageError

from .const import DOMAIN

_LOGGER = logging.getLogger(__name__)
_FFMPEG_TIMEOUT = 300


def video_filename(path: str) -> str:
    """Keep query parameters and fragments out of provider labels and events."""
    return os.path.basename(urlsplit(path.strip()).path)


class MediaProcessor:
    def __init__(self, hass, client):
        self.hass = hass
        self.session = async_get_clientsession(self.hass)
        self.client = client
        self.base64_images = []
        self.filenames = []
        self.snapshots_path = f"/media/{DOMAIN}/snapshots/"
        self.key_frame = ""

    async def _encode_image(self, img):
        """Encode image as base64"""
        img_byte_arr = io.BytesIO()
        img.save(img_byte_arr, format="JPEG")
        base64_image = base64.b64encode(img_byte_arr.getvalue()).decode("utf-8")
        return base64_image

    async def _save_clip(
        self, clip_data=None, clip_path=None, image_data=None, image_path=None
    ):
        _LOGGER.debug(f"Saving clip to {clip_path} and image to {image_path}")
        # Ensure dir exists
        await self.hass.loop.run_in_executor(
            None, partial(os.makedirs, self.snapshots_path, exist_ok=True)
        )

        def _run_save_clips(clip_data, clip_path, image_data, image_path):
            _LOGGER.info(f"[save_clip] clip: {clip_path}, image: {image_path}")
            if image_data:
                with open(image_path, "wb") as f:
                    if type(image_data) == bytes:
                        f.write(image_data)
                    else:
                        f.write(base64.b64decode(image_data))
            elif clip_data:
                with open(clip_path, "wb") as f:
                    f.write(clip_data)

        await self.hass.loop.run_in_executor(
            None, _run_save_clips, clip_data, clip_path, image_data, image_path
        )

    def _convert_to_rgb(self, img):
        if img.mode == "RGBA" or img.format == "GIF":
            img = img.convert("RGB")
        return img

    async def _expose_image(self, frame_name, image_data, uid, frame_path=None):
        # ensure /media/llmvision/snapshots dir exists
        await self.hass.loop.run_in_executor(
            None,
            partial(os.makedirs, f"/media/{DOMAIN}/snapshots", exist_ok=True),
        )
        if self.key_frame == "":
            filename = f"/media/{DOMAIN}/snapshots/{uid}-{frame_name}.jpg"
            self.key_frame = filename
            if image_data is None and frame_path is not None:
                # open image in hass.loop
                with await self.hass.loop.run_in_executor(
                    None, Image.open, frame_path
                ) as image:
                    await self.hass.loop.run_in_executor(None, image.load)
                    image_data = await self._encode_image(image)
            await self._save_clip(image_data=image_data, image_path=filename)

    def _similarity_score(self, previous_frame, current_frame_gray):
        """
        SSIM by Z. Wang: https://ece.uwaterloo.ca/~z70wang/research/ssim/
        Paper:  Z. Wang, A. C. Bovik, H. R. Sheikh and E. P. Simoncelli,
        "Image quality assessment: From error visibility to structural similarity," IEEE Transactions on Image Processing, vol. 13, no. 4, pp. 600-612, Apr. 2004.
        """
        K1 = 0.005
        K2 = 0.015
        L = 255

        C1 = (K1 * L) ** 2
        C2 = (K2 * L) ** 2

        previous_frame_np = np.array(previous_frame)
        current_frame_np = np.array(current_frame_gray)

        # Ensure both frames have same dimensions
        if previous_frame_np.shape != current_frame_np.shape:
            min_shape = np.minimum(previous_frame_np.shape, current_frame_np.shape)
            previous_frame_np = previous_frame_np[: min_shape[0], : min_shape[1]]
            current_frame_np = current_frame_np[: min_shape[0], : min_shape[1]]

        # Calculate mean (mu)
        mu1 = np.mean(previous_frame_np, dtype=np.float64)
        mu2 = np.mean(current_frame_np, dtype=np.float64)

        # Calculate variance (sigma^2) and covariance (sigma12)
        sigma1_sq = np.var(previous_frame_np, dtype=np.float64, mean=mu1)
        sigma2_sq = np.var(current_frame_np, dtype=np.float64, mean=mu2)
        sigma12 = np.cov(
            previous_frame_np.flatten(), current_frame_np.flatten(), dtype=np.float64
        )[0, 1]

        # Calculate SSIM
        ssim = ((2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)) / (
            (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
        )

        return ssim

    def _score_frame(
        self, data: bytes, previous: np.ndarray | None
    ) -> tuple[np.ndarray, float | None]:
        """Decode and compare in the executor, away from the HA event loop."""
        with Image.open(io.BytesIO(data)) as image:
            gray = np.asarray(image.convert("L"))
        score = None if previous is None else self._similarity_score(previous, gray)
        return gray, score

    async def _select_keyframe_index(
        self, reference_frame_bytes: bytes, candidate_frames_bytes: list[bytes]
    ) -> int:
        """Pick the frame most different from the reference."""
        reference, _ = await self.hass.loop.run_in_executor(
            None, self._score_frame, reference_frame_bytes, None
        )
        best_idx = 0
        best_score = float("inf")
        for idx, data in enumerate(candidate_frames_bytes):
            _, score = await self.hass.loop.run_in_executor(
                None, self._score_frame, data, reference
            )
            if score is not None and score < best_score:
                best_score = score
                best_idx = idx
        return best_idx

    async def resize_image(
        self, target_width, image_path=None, image_data=None, img=None
    ):
        """Resize image to target_width"""
        base64_image = None

        if image_path:
            # Open the image file
            img = await self.hass.loop.run_in_executor(None, Image.open, image_path)
            with img:
                await self.hass.loop.run_in_executor(None, img.load)
                # Check if the image is a GIF and convert if necessary
                img = self._convert_to_rgb(img)
                # calculate new height based on aspect ratio
                width, height = img.size
                aspect_ratio = width / height
                target_height = int(target_width / aspect_ratio)

                # Resize the image only if it's larger than the target size
                if width > target_width or height > target_height:
                    img = img.resize((target_width, target_height))

                # Encode the image to base64
                base64_image = await self._encode_image(img)

        elif image_data:
            # Convert the image to base64
            img_byte_arr = io.BytesIO()
            img_byte_arr.write(image_data)
            img = await self.hass.loop.run_in_executor(None, Image.open, img_byte_arr)
            with img:
                await self.hass.loop.run_in_executor(None, img.load)
                img = self._convert_to_rgb(img)
                # calculate new height based on aspect ratio
                width, height = img.size
                aspect_ratio = width / height
                target_height = int(target_width / aspect_ratio)

                if width > target_width or height > target_height:
                    img = img.resize((target_width, target_height))

                base64_image = await self._encode_image(img)
        elif img:
            with img:
                img = self._convert_to_rgb(img)
                # calculate new height based on aspect ratio
                width, height = img.size
                aspect_ratio = width / height
                target_height = int(target_width / aspect_ratio)

                if width > target_width or height > target_height:
                    img = img.resize((target_width, target_height))

                base64_image = await self._encode_image(img)

        if base64_image is None:
            raise ServiceValidationError("No image data provided for resize_image")

        return base64_image

    async def _fetch(
        self,
        url: str,
        target_file: str | None = None,
        max_retries: int = 2,
        retry_delay: float = 1,
        entity_name: str | None = None,
    ) -> bytes | None:
        """Return a frame, or stream a complete clip to disk before returning."""
        source = f"Camera {entity_name}" if entity_name else "Media"
        for attempt in range(max_retries):
            if attempt:
                await asyncio.sleep(retry_delay)
            try:
                async with self.session.get(url) as response:
                    if not response.ok:
                        _LOGGER.warning(
                            "%s fetch failed (HTTP %s)", source, response.status
                        )
                        continue
                    if target_file is None:
                        return await response.read()

                    written = 0
                    async with async_open(target_file, "wb") as output:
                        async for data in response.content.iter_any():
                            await output.write(data)
                            written += len(data)
                    if written:
                        return None
                    _LOGGER.warning("Empty video download")
            except (ClientError, OSError, RuntimeError) as err:
                # Client exceptions can contain signed URLs and camera tokens.
                _LOGGER.warning("%s fetch failed (%s)", source, type(err).__name__)

        if target_file is not None:
            # A failed stream can leave a nonempty prefix on disk.
            raise ServiceValidationError("Failed to fetch video")
        return None

    async def record(
        self,
        image_entities,
        duration,
        max_frames,
        target_width,
        include_filename,
        expose_images,
    ):
        """Wrapper for client.add_frame with integrated recorder

        Args:
            image_entities (list[string]): List of camera entities to record
            duration (float): Duration in seconds to record
            target_width (int): Target width for the images in pixels
        """

        if duration is None or duration < 3:
            interval = 1
        elif duration < 10:
            interval = 2
        elif duration < 30:
            interval = 3
        elif duration < 60:
            interval = 5
        else:
            interval = 5
        camera_frames = {}
        first_frames = {}
        # Track successful image entities (cameras that successfully captured frames)
        successful_image_entities = set()

        # Record on a separate thread for each camera
        async def record_camera(image_entity, camera_number):
            start = time.time()
            frame_counter = 0
            frames = {}
            previous_frame = None
            iteration_time = 0

            base_url = get_url(self.hass)

            while time.time() - start < duration + iteration_time:
                fetch_start_time = time.time()
                entity_state = self.hass.states.get(image_entity)

                # Check if entity exists
                if entity_state is None:
                    _LOGGER.error(f"Camera {image_entity} does not exist")
                    await asyncio.sleep(interval)
                    continue

                entity_picture = entity_state.attributes.get("entity_picture")

                # Skip if camera is offline or entity_picture unavailable
                if not entity_picture:
                    _LOGGER.warning(
                        f"Camera {image_entity} is offline or does not have entity_picture attribute"
                    )
                    await asyncio.sleep(interval)
                    continue

                frame_url = base_url + entity_picture
                frame_data = await self._fetch(frame_url, entity_name=image_entity)

                # Skip frame if fetch failed
                if not frame_data:
                    await asyncio.sleep(interval)
                    continue

                fetch_duration = time.time() - fetch_start_time
                _LOGGER.info(f"Fetched {image_entity} in {fetch_duration:.2f} seconds")

                preprocessing_start_time = time.time()

                with await self.hass.loop.run_in_executor(
                    None, Image.open, io.BytesIO(frame_data)
                ) as img:
                    current_frame_gray = np.array(img.convert("L"))

                    if previous_frame is not None:
                        score = self._similarity_score(
                            previous_frame, current_frame_gray
                        )
                        # Encode the image back to bytes
                        buffer = io.BytesIO()
                        img.save(buffer, format="JPEG")
                        frame_data = buffer.getvalue()

                        # Use either entity name or assign number to each camera
                        if include_filename:
                            parts = [
                                image_entity.replace("camera.", ""),
                                "frame",
                                str(frame_counter),
                            ]
                        else:
                            parts = [
                                f"camera{camera_number}",
                                "frame",
                                str(frame_counter),
                            ]
                        frame_label = "-".join(parts)
                        frames.update(
                            {
                                frame_label: {
                                    "frame_data": frame_data,
                                    "ssim_score": score,
                                    "camera_number": camera_number,
                                    "frame_index": frame_counter,
                                }
                            }
                        )

                        frame_counter += 1
                        previous_frame = current_frame_gray
                    else:
                        # Current frame is first frame
                        previous_frame = current_frame_gray
                        # Normalize to JPEG
                        buffer = io.BytesIO()
                        img.save(buffer, format="JPEG")
                        first_bytes = buffer.getvalue()
                        if include_filename:
                            parts = [
                                image_entity.replace("camera.", ""),
                                "frame",
                                str(frame_counter),
                            ]
                        else:
                            parts = [
                                f"camera{camera_number}",
                                "frame",
                                str(frame_counter),
                            ]
                        frame_label = "-".join(parts)
                        first_frames[image_entity] = (frame_label, first_bytes)
                        # Mark this camera as successful
                        successful_image_entities.add(image_entity)
                        frame_counter += 1

                preprocessing_duration = time.time() - preprocessing_start_time
                _LOGGER.info(
                    f"Preprocessing took: {preprocessing_duration:.2f} seconds"
                )

                adjusted_interval = max(
                    0, interval - fetch_duration - preprocessing_duration
                )

                if iteration_time == 0:
                    iteration_time = time.time() - start
                    _LOGGER.info(
                        f"First iteration took: {iteration_time:.2f} seconds, interval adjusted to: {adjusted_interval}"
                    )

                await asyncio.sleep(adjusted_interval)

            camera_frames.update({image_entity: frames})

        camera_names = ", ".join(
            entity.replace("camera.", "") for entity in image_entities
        )
        _LOGGER.info(f"Recording {camera_names} for {duration} seconds")

        # start threads for each camera
        await asyncio.gather(
            *(
                record_camera(image_entity, image_entities.index(image_entity))
                for image_entity in image_entities
            )
        )

        # Check if any cameras successfully captured frames
        if len(successful_image_entities) == 0:
            raise ServiceValidationError(
                "No cameras available - all cameras offline or unavailable"
            )

        # Extract frames and their SSIM scores
        frames_with_scores = []
        for frame in camera_frames:
            for frame_name, frame_data in camera_frames[frame].items():
                frames_with_scores.append(
                    (
                        frame_name,
                        frame_data["frame_data"],
                        frame_data["ssim_score"],
                        frame_data["camera_number"],
                        frame_data["frame_index"],
                    )
                )

        # Sort frames by SSIM score
        frames_with_scores.sort(key=lambda x: x[2])

        # Frame selection: prepend first frames, then best-scored (respect max_frames)
        selected_frames = []
        remaining = max(0, max_frames)

        # Prepend first frames in the order of requested entities
        for entity in image_entities:
            if remaining <= 0:
                break
            if entity in first_frames:
                label, data = first_frames[entity]
                selected_frames.append((label, data, None))
                remaining -= 1

        # Fill remaining slots with best scored frames, then restore stable capture order
        best_rest = frames_with_scores[:remaining]
        best_rest.sort(key=lambda x: (x[4], x[3]))
        for name, data, score, _, _ in best_rest:
            selected_frames.append((name, data, score))

        # Add selected frames to client
        if selected_frames:
            # Choose keyframe among the selected frames using the last as reference
            reference_bytes = selected_frames[-1][1]
            candidate_bytes = [data for _, data, _ in selected_frames]
            key_idx = await self._select_keyframe_index(
                reference_bytes, candidate_bytes
            )

            # Add all frames (resized) and expose only the chosen keyframe
            resized_base64 = []
            for frame_name, frame_data, _ in selected_frames:
                resized_image = await self.resize_image(
                    target_width=target_width, image_data=frame_data
                )
                resized_base64.append(resized_image)
                self.client.add_frame(base64_image=resized_image, filename=frame_name)

            if expose_images:
                key_name = selected_frames[key_idx][0]
                key_b64 = resized_base64[key_idx]
                await self._expose_image(
                    frame_name=key_name.split("-")[0],
                    image_data=key_b64,
                    uid=str(uuid.uuid4())[:8],
                )

    async def add_images(
        self, image_entities, image_paths, target_width, include_filename, expose_images
    ):
        """Wrapper for client.add_frame for images"""
        base_url = get_url(self.hass)
        # Track successful image entities (cameras that successfully provided frames)
        successful_image_entities = 0

        if image_entities:
            for image_entity in image_entities:
                try:
                    entity_state = self.hass.states.get(image_entity)

                    # Check if entity exists
                    if entity_state is None:
                        _LOGGER.error(f"Camera {image_entity} does not exist")
                        continue

                    entity_picture = entity_state.attributes.get("entity_picture")

                    # Skip if camera is offline or entity_picture unavailable
                    if not entity_picture:
                        _LOGGER.warning(
                            f"Camera {image_entity} is offline or does not have entity_picture attribute"
                        )
                        continue

                    image_url = base_url + entity_picture
                    image_data = await self._fetch(image_url, entity_name=image_entity)

                    # Skip frame if fetch failed
                    if not image_data:
                        _LOGGER.warning(f"Camera {image_entity}: Failed to fetch image")
                        continue

                    # If entity snapshot requested, use entity name as 'filename'
                    resized_image = await self.resize_image(
                        target_width=target_width, image_data=image_data
                    )
                    self.client.add_frame(
                        base64_image=resized_image,
                        filename=(
                            entity_state.attributes.get("friendly_name")
                            if include_filename
                            else ""
                        ),
                    )

                    if expose_images:
                        await self._expose_image(
                            frame_name="0",
                            image_data=resized_image,
                            uid=str(uuid.uuid4())[:8],
                        )

                    successful_image_entities += 1

                except AttributeError as e:
                    _LOGGER.error(
                        f"Camera {image_entity}: AttributeError accessing entity attributes: {e}"
                    )
                    raise ServiceValidationError(
                        f"Error accessing camera entity {image_entity}: {e}"
                    )

            # Check if any cameras were successful
            if successful_image_entities == 0:
                raise ServiceValidationError(
                    "No cameras available - all cameras offline or unavailable"
                )
        if image_paths:
            for image_path in image_paths:
                try:
                    image_path = image_path.strip()

                    if not os.path.exists(image_path):
                        raise ServiceValidationError(
                            f"File {image_path} does not exist"
                        )

                    filename = ""

                    if include_filename:
                        filename = image_path.split("/")[-1].split(".")[-2]

                    image_data = await self.resize_image(
                        target_width=target_width, image_path=image_path
                    )

                    self.client.add_frame(base64_image=image_data, filename=filename)

                    if expose_images:
                        await self._expose_image(
                            frame_name="0",
                            image_data=image_data,
                            uid=str(uuid.uuid4())[:8],
                        )
                except Exception as e:
                    raise ServiceValidationError(f"Error: {e}")
        return self.client

    async def _read_video_frames(
        self, stdout: asyncio.StreamReader, max_frames: int
    ) -> list[tuple[int, bytes]]:
        """Keep the first frame and the least similar successors in capture order."""
        first = None
        best: list[tuple[float, int, bytes]] = []
        previous = None
        index = 0
        buffer = bytearray()

        while chunk := await asyncio.wait_for(stdout.read(65536), timeout=30):
            # Check the previous byte too: the JPEG end marker may span reads.
            offset = max(0, len(buffer) - 1)
            buffer.extend(chunk)
            while (end := buffer.find(b"\xff\xd9", offset)) != -1:
                offset = 0
                start = buffer.find(b"\xff\xd8", 0, end)
                data = bytes(buffer[start : end + 2]) if start != -1 else b""
                del buffer[: end + 2]
                if not data or (first is not None and max_frames == 1):
                    continue
                try:
                    previous, score = await self.hass.loop.run_in_executor(
                        None, self._score_frame, data, previous
                    )
                except UnidentifiedImageError:
                    _LOGGER.warning("Ignoring invalid JPEG from ffmpeg")
                    continue

                if score is None:
                    first = (index, data)
                else:
                    # Keep at most max_frames JPEGs, even for long recordings.
                    insort(best, (score, index, data))
                    if len(best) >= max_frames:
                        best.pop()
                index += 1

        if first is None:
            return []
        return [first, *sorted((i, data) for _, i, data in best)]

    async def _extract_video_frames(
        self, path: str, max_frames: int, *, local: bool
    ) -> list[tuple[int, bytes]]:
        """Run ffmpeg with bounded reads, and reap it before releasing the clip."""
        process = await asyncio.create_subprocess_exec(
            "ffmpeg",
            "-nostdin",
            "-hide_banner",
            "-loglevel",
            "error",
            *(["-hwaccel", "auto"] if local else []),
            "-an",
            "-sn",
            "-dn",
            "-i",
            path,
            "-vf",
            r"select=eq(pict_type\,I)",
            "-vsync",
            "0",
            "-q:v",
            "5",
            "-f",
            "image2pipe",
            "-vcodec",
            "mjpeg",
            "-",
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            async with asyncio.timeout(_FFMPEG_TIMEOUT):
                if process.stdout is None:
                    raise ServiceValidationError("ffmpeg stdout not available")
                frames = await self._read_video_frames(process.stdout, max_frames)
                await process.wait()
        except TimeoutError as err:
            raise ServiceValidationError("FFmpeg video processing timed out") from err
        finally:
            if process.returncode is None:
                with suppress(ProcessLookupError):
                    process.kill()
                # wait() alone can hang when the stdout transport is paused.
                await process.communicate()

        if process.returncode != 0:
            raise ServiceValidationError(
                f"FFmpeg failed with return code {process.returncode}"
            )
        if not frames:
            raise ServiceValidationError("No frames extracted from video.")
        return frames

    async def add_video(
        self,
        video_path: str,
        base_url: str | None = None,
        max_frames: int = 10,
        target_width: int = 640,
        include_filename: bool = False,
        expose_images: bool = False,
    ) -> None:
        """Resolve a clip, extract keyframes and add them to the analysis."""
        if max_frames < 1:
            raise ServiceValidationError("max_frames must be at least 1")
        try:
            video_path = video_path.strip()
            if is_media_source_id(video_path):
                media = await async_resolve_media(
                    self.hass, video_path, target_media_player=None
                )
                video_path = (
                    str(media.path)
                    if media.path is not None
                    else async_process_play_media_url(self.hass, media.url)
                )
            elif video_path.startswith("/api/"):
                if "authSig" not in parse_qs(urlsplit(video_path).query):
                    video_path = async_sign_path(
                        self.hass, video_path, timedelta(minutes=5)
                    )
                video_path = (base_url or get_url(self.hass)) + video_path

            name, suffix = os.path.splitext(video_filename(video_path))
            if urlsplit(video_path).scheme in ("http", "https"):
                # MP4 metadata may be at the end, so ffmpeg needs a seekable file.
                with tempfile.NamedTemporaryFile(
                    suffix=suffix or ".mp4", delete_on_close=False
                ) as clip:
                    clip.close()
                    await self._fetch(video_path, target_file=clip.name)
                    frames = await self._extract_video_frames(
                        clip.name, max_frames, local=False
                    )
            else:
                frames = await self._extract_video_frames(
                    video_path, max_frames, local=True
                )

            key_index = None
            if expose_images:
                key_index = await self._select_keyframe_index(
                    frames[0][1], [data for _, data in frames]
                )

            for index, (original_index, data) in enumerate(frames):
                resized = await self.resize_image(
                    target_width=target_width, image_data=data
                )
                self.client.add_frame(
                    base64_image=resized,
                    filename=(
                        f"{name} (frame {index + 1})"
                        if include_filename
                        else f"Video frame {index + 1}"
                    ),
                )
                if index == key_index:
                    await self._expose_image(
                        frame_name=str(original_index + 1),
                        image_data=resized,
                        uid=str(uuid.uuid4())[:8],
                    )
        except ServiceValidationError:
            raise
        except FileNotFoundError as err:
            raise ServiceValidationError("Video file or ffmpeg not found") from err
        except (
            HomeAssistantError,
            OSError,
            ValueError,
            Image.DecompressionBombError,
        ) as err:
            raise ServiceValidationError(
                f"Error processing video ({type(err).__name__})"
            ) from None

    async def add_videos(
        self,
        video_paths: list[str] | None,
        event_ids: list[str] | None,
        max_frames: int,
        target_width: int,
        include_filename: bool,
        expose_images: bool,
    ):
        """Process clips concurrently and stop sibling jobs on failure."""
        paths = list(video_paths or [])
        paths.extend(
            f"/api/frigate/notifications/{event_id}/clip.mp4"
            for event_id in event_ids or []
        )
        try:
            async with asyncio.TaskGroup() as group:
                for path in paths:
                    group.create_task(
                        self.add_video(
                            video_path=path,
                            max_frames=max_frames,
                            target_width=target_width,
                            include_filename=include_filename,
                            expose_images=expose_images,
                        )
                    )
        except* ServiceValidationError as errors:
            # Preserve the service's single validation error for HA callers.
            raise errors.exceptions[0] from None

        return self.client

    async def add_streams(
        self,
        image_entities,
        duration,
        max_frames,
        target_width,
        include_filename,
        expose_images,
    ):
        if image_entities:
            await self.record(
                image_entities=image_entities,
                duration=duration,
                max_frames=max_frames,
                target_width=target_width,
                include_filename=include_filename,
                expose_images=expose_images,
            )
        return self.client

    async def add_visual_data(
        self, image_entities, image_paths, target_width, include_filename, expose_images
    ):
        """Wrapper for add_images for visual data"""
        await self.add_images(
            image_entities=image_entities,
            image_paths=image_paths,
            target_width=target_width,
            include_filename=include_filename,
            expose_images=expose_images,
        )
        return self.client
