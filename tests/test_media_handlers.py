"""Unit tests for media_handlers.py module."""
import asyncio
import base64
import io
import logging
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from homeassistant.exceptions import ServiceValidationError
from PIL import Image

from custom_components.llmvision.media_handlers import MediaProcessor


def _make_jpeg_bytes(color):
    """Create JPEG bytes for a solid-color test image."""
    buffer = io.BytesIO()
    Image.new("RGB", (16, 16), color=color).save(buffer, format="JPEG")
    return buffer.getvalue()


class _AsyncResponseContext:
    """Minimal async context manager for aiohttp-style responses."""

    def __init__(self, response):
        self._response = response

    async def __aenter__(self):
        return self._response

    async def __aexit__(self, exc_type, exc, tb):
        return False


class _StreamingContent:
    """Streaming response content stub."""

    def __init__(self, chunks):
        self._chunks = list(chunks)

    async def iter_any(self):
        for chunk in self._chunks:
            yield chunk


class TestMediaProcessor:
    """Test MediaProcessor class."""

    @pytest.fixture
    def mock_hass(self):
        """Create a mock Home Assistant instance."""
        hass = Mock()
        hass.loop = Mock()
        hass.loop.run_in_executor = AsyncMock(
            side_effect=lambda _executor, func, *args: func(*args)
        )
        hass.states = Mock()
        hass.states.get = Mock()
        hass.config = Mock()
        hass.config.path = Mock(return_value="/mock/path")
        return hass

    @pytest.fixture
    def mock_client(self):
        """Create a mock client."""
        client = Mock()
        client.add_frame = Mock()
        return client

    @pytest.fixture
    def processor(self, mock_hass, mock_client):
        """Create a MediaProcessor instance."""
        with patch('custom_components.llmvision.media_handlers.async_get_clientsession'):
            return MediaProcessor(mock_hass, mock_client)

    def test_init(self, processor, mock_hass, mock_client):
        """Test MediaProcessor initialization."""
        assert processor.hass == mock_hass
        assert processor.client == mock_client
        assert processor.base64_images == []
        assert processor.filenames == []
        assert processor.key_frame == ""

    @pytest.mark.asyncio
    async def test_encode_image(self, processor):
        """Test _encode_image method."""
        # Create a simple test image
        img = Image.new('RGB', (100, 100), color='red')

        result = await processor._encode_image(img)

        assert isinstance(result, str)
        assert len(result) > 0
        # Verify it's valid base64
        base64.b64decode(result)

    @pytest.mark.asyncio
    async def test_save_clip_writes_base64_image(self, processor, tmp_path):
        """_save_clip should decode base64 image payloads before writing."""
        output = tmp_path / "snapshot.jpg"

        with patch("custom_components.llmvision.media_handlers.os.makedirs"):
            await processor._save_clip(
                image_data=base64.b64encode(b"image-bytes").decode("utf-8"),
                image_path=str(output),
            )

        assert output.read_bytes() == b"image-bytes"

    @pytest.mark.asyncio
    async def test_expose_image_uses_frame_path_once(self, processor, tmp_path):
        """_expose_image should derive image data from a file only for the first keyframe."""
        source = tmp_path / "frame.jpg"
        source.write_bytes(_make_jpeg_bytes("navy"))
        processor._save_clip = AsyncMock()

        with patch("custom_components.llmvision.media_handlers.os.makedirs"):
            await processor._expose_image(
                frame_name="7",
                image_data=None,
                uid="deadbeef",
                frame_path=str(source),
            )
            await processor._expose_image(
                frame_name="8",
                image_data="ignored",
                uid="second",
            )

        assert processor.key_frame.endswith("deadbeef-7.jpg")
        processor._save_clip.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_select_keyframe_index_picks_lowest_similarity(self, processor):
        """_select_keyframe_index should return the most dissimilar candidate."""
        processor._similarity_score = Mock(side_effect=[0.8, 0.2, 0.5])

        result = await processor._select_keyframe_index(
            _make_jpeg_bytes("black"),
            [
                _make_jpeg_bytes("gray"),
                _make_jpeg_bytes("white"),
                _make_jpeg_bytes("red"),
            ],
        )

        assert result == 1

    def test_convert_to_rgb_rgba(self, processor):
        """Test _convert_to_rgb with RGBA image."""
        img = Image.new('RGBA', (100, 100), color=(255, 0, 0, 128))

        result = processor._convert_to_rgb(img)

        assert result.mode == 'RGB'

    def test_convert_to_rgb_already_rgb(self, processor):
        """Test _convert_to_rgb with RGB image."""
        img = Image.new('RGB', (100, 100), color='red')

        result = processor._convert_to_rgb(img)

        assert result.mode == 'RGB'

    @pytest.mark.asyncio
    async def test_resize_image_with_img(self, processor):
        """Test resize_image with PIL Image object."""
        # Create a test image
        img = Image.new('RGB', (200, 100), color='blue')

        result = await processor.resize_image(
            target_width=100,
            img=img
        )

        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_resize_image_with_image_path(self, processor, tmp_path):
        """resize_image should support file-based inputs."""
        image_path = tmp_path / "photo.jpg"
        image_path.write_bytes(_make_jpeg_bytes("green"))

        result = await processor.resize_image(
            target_width=8, image_path=str(image_path)
        )

        assert isinstance(result, str)
        assert len(result) > 0

    @pytest.mark.asyncio
    async def test_resize_image_requires_input(self, processor):
        """resize_image should reject empty inputs."""
        with pytest.raises(ServiceValidationError, match="No image data provided"):
            await processor.resize_image(target_width=10)

    def test_similarity_score(self, processor):
        """Test _similarity_score method."""
        # Create two similar images
        img1 = Image.new('L', (100, 100), color=128)
        img2 = Image.new('L', (100, 100), color=130)

        score = processor._similarity_score(img1, img2)

        assert isinstance(score, float)
        assert 0 <= score <= 1

    @pytest.mark.asyncio
    async def test_fetch_retries_until_success(self, processor):
        """_fetch should retry failed responses before succeeding."""
        first = SimpleNamespace(ok=False, status=500)
        second = SimpleNamespace(
            ok=True, status=200, read=AsyncMock(return_value=b"ok")
        )
        processor.session.get.side_effect = [
            _AsyncResponseContext(first),
            _AsyncResponseContext(second),
        ]

        with patch(
            "custom_components.llmvision.media_handlers.asyncio.sleep",
            AsyncMock(),
        ):
            result = await processor._fetch("http://camera/frame.jpg", retry_delay=0)

        assert result == b"ok"

    @pytest.mark.asyncio
    async def test_fetch_returns_none_after_exhausted_errors(self, processor):
        """_fetch should return None after repeated exceptions."""
        processor.session.get.side_effect = RuntimeError("boom")

        with patch(
            "custom_components.llmvision.media_handlers.asyncio.sleep",
            AsyncMock(),
        ):
            result = await processor._fetch(
                "http://camera/frame.jpg",
                max_retries=2,
                retry_delay=0,
                entity_name="front",
            )

        assert result is None

    @pytest.mark.asyncio
    async def test_record_returns_frames_in_capture_order(self, processor):
        """Selected stream frames should be emitted in capture order."""
        clock = {"now": 0.0}

        async def fake_sleep(delay):
            clock["now"] += delay

        processor.hass.states.get.return_value = SimpleNamespace(
            attributes={"entity_picture": "/api/camera_proxy/camera.front"}
        )
        frame_iter = iter(
            [
                _make_jpeg_bytes("black"),
                _make_jpeg_bytes("gray"),
                _make_jpeg_bytes("white"),
            ]
        )

        async def fake_fetch(*args, **kwargs):
            frame = next(frame_iter, None)
            if frame is None:
                clock["now"] = 10.0
            return frame

        processor._fetch = AsyncMock(side_effect=fake_fetch)
        processor._similarity_score = Mock(side_effect=[0.9, 0.1])
        processor.resize_image = AsyncMock(
            side_effect=["encoded-0", "encoded-1", "encoded-2"]
        )
        processor._select_keyframe_index = AsyncMock(return_value=0)

        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ), patch(
            "custom_components.llmvision.media_handlers.time.time",
            side_effect=lambda: clock["now"],
        ), patch(
            "custom_components.llmvision.media_handlers.asyncio.sleep",
            side_effect=fake_sleep,
        ):
            await processor.record(
                image_entities=["camera.front"],
                duration=2.5,
                max_frames=3,
                target_width=128,
                include_filename=False,
                expose_images=False,
            )

        assert [
            call.kwargs["filename"]
            for call in processor.client.add_frame.call_args_list
        ] == ["camera0-frame-0", "camera0-frame-1", "camera0-frame-2"]
        assert [
            call.kwargs["base64_image"]
            for call in processor.client.add_frame.call_args_list
        ] == ["encoded-0", "encoded-1", "encoded-2"]

    @pytest.mark.asyncio
    async def test_record_raises_when_no_cameras_available(self, processor):
        """record should fail when all cameras are unavailable."""
        clock = {"now": 0.0}

        async def fake_sleep(delay):
            clock["now"] += delay

        processor.hass.states.get.return_value = None

        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ), patch(
            "custom_components.llmvision.media_handlers.time.time",
            side_effect=lambda: clock["now"],
        ), patch(
            "custom_components.llmvision.media_handlers.asyncio.sleep",
            side_effect=fake_sleep,
        ), pytest.raises(
            ServiceValidationError, match="No cameras available"
        ):
            await processor.record(
                image_entities=["camera.front"],
                duration=0.1,
                max_frames=1,
                target_width=64,
                include_filename=False,
                expose_images=False,
            )

    @pytest.mark.asyncio
    async def test_add_images_supports_entities_and_paths(self, processor, tmp_path):
        """add_images should add frames from both camera entities and file paths."""
        image_path = tmp_path / "still.jpg"
        image_path.write_bytes(_make_jpeg_bytes("teal"))
        entity_state = SimpleNamespace(
            attributes={
                "entity_picture": "/api/camera_proxy/camera.front",
                "friendly_name": "Front Door",
            }
        )
        processor.hass.states.get.return_value = entity_state
        processor._fetch = AsyncMock(return_value=b"entity-bytes")
        processor.resize_image = AsyncMock(side_effect=["entity-frame", "path-frame"])
        processor._expose_image = AsyncMock()

        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ):
            result = await processor.add_images(
                image_entities=["camera.front"],
                image_paths=[str(image_path)],
                target_width=128,
                include_filename=True,
                expose_images=True,
            )

        assert result is processor.client
        assert [
            call.kwargs["filename"]
            for call in processor.client.add_frame.call_args_list
        ] == ["Front Door", "still"]
        assert processor._expose_image.await_count == 2

    @pytest.mark.asyncio
    async def test_add_images_raises_for_missing_file(self, processor):
        """add_images should reject missing local image files."""
        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ), pytest.raises(ServiceValidationError, match="does not exist"):
            await processor.add_images(
                image_entities=[],
                image_paths=["/missing/file.jpg"],
                target_width=128,
                include_filename=False,
                expose_images=False,
            )

    @pytest.mark.asyncio
    async def test_add_images_raises_when_all_cameras_unavailable(self, processor):
        """add_images should fail when no camera image can be obtained."""
        processor.hass.states.get.return_value = None

        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ), pytest.raises(ServiceValidationError, match="No cameras available"):
            await processor.add_images(
                image_entities=["camera.front"],
                image_paths=[],
                target_width=128,
                include_filename=False,
                expose_images=False,
            )

    @pytest.mark.asyncio
    async def test_add_images_wraps_attribute_errors(self, processor):
        """add_images should surface malformed entity state access as validation errors."""
        processor.hass.states.get.return_value = object()

        with patch(
            "custom_components.llmvision.media_handlers.get_url",
            return_value="http://ha.local",
        ), pytest.raises(ServiceValidationError, match="Error accessing camera entity"):
            await processor.add_images(
                image_entities=["camera.front"],
                image_paths=[],
                target_width=128,
                include_filename=False,
                expose_images=False,
            )

    @pytest.fixture
    def ffmpeg(self, processor):
        """Keep the real JPEG processing, substituting only the subprocess."""
        process = Mock(spec=asyncio.subprocess.Process)
        process.stdout = Mock(read=AsyncMock(return_value=b""))
        process.stderr = None
        process.returncode = 0
        with patch("asyncio.create_subprocess_exec", return_value=process) as start:
            yield start

    @pytest.fixture
    def download(self, processor, tmp_path, monkeypatch):
        """Stream synthetic bytes to a real temporary file."""
        monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
        response = SimpleNamespace(ok=True, content=_StreamingContent([b"abc", b"def"]))
        processor.session.get.return_value = _AsyncResponseContext(response)
        return response

    @pytest.mark.parametrize("split", [False, True])
    async def test_video_selection_is_independent_of_pipe_chunks(
        self, processor, ffmpeg, split
    ):
        """Always keep the first frame and the most movement, in capture order."""
        frames = [_make_jpeg_bytes(c) for c in ("black", "red", "gray", "white")]
        payload = b"".join(frames)
        # Split both JPEG markers across reads, or deliver all frames at once.
        chunks = (
            [payload]
            if not split
            else [
                frames[0][:-1],
                frames[0][-1:] + frames[1][:1],
                frames[1][1:],
                frames[2],
                frames[3],
            ]
        )
        ffmpeg.return_value.stdout.read.side_effect = [*chunks, b""]
        processor._similarity_score = Mock(side_effect=[0.8, 0.3, 0.1])
        processor.resize_image = AsyncMock(
            side_effect=lambda target_width, image_data: frames.index(image_data)
        )

        await processor.add_video("/tmp/clip.mp4", "http://ha.local", max_frames=3)

        assert [
            call.kwargs["base64_image"]
            for call in processor.client.add_frame.call_args_list
        ] == [0, 2, 3]

    async def test_video_signs_only_download_and_removes_clip(
        self, processor, ffmpeg, download, tmp_path, caplog
    ):
        signed = "/api/signed/path?authSig=synthetic-signature"
        ffmpeg.return_value.stdout.read.side_effect = [
            b"\xff\xd8invalid\xff\xd9",
            _make_jpeg_bytes("red"),
            _make_jpeg_bytes("blue"),
            b"",
        ]
        processor._expose_image = AsyncMock()

        def start(*args, **kwargs):
            clip = Path(args[args.index("-i") + 1])
            assert clip.parent == tmp_path
            assert clip.read_bytes() == b"abcdef"
            return ffmpeg.return_value

        ffmpeg.side_effect = start
        with (
            patch(
                "custom_components.llmvision.media_handlers.async_sign_path",
                return_value=signed,
            ),
            patch(
                "custom_components.llmvision.media_handlers.get_url",
                return_value="http://ha.local",
            ),
            caplog.at_level(logging.DEBUG),
        ):
            await processor.add_video(
                "/api/frigate/notifications/test/clip.mp4",
                max_frames=1,
                include_filename=True,
                expose_images=True,
            )

        processor.session.get.assert_called_once_with("http://ha.local" + signed)
        processor.client.add_frame.assert_called_once()
        assert (
            processor.client.add_frame.call_args.kwargs["filename"] == "path (frame 1)"
        )
        assert "synthetic-signature" not in caplog.text
        processor._expose_image.assert_awaited_once()
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize("partial", [False, True])
    async def test_failed_download_never_reaches_ffmpeg(
        self, processor, ffmpeg, download, tmp_path, partial, caplog
    ):
        async def chunks():
            if partial:
                yield b"partial"
                raise ConnectionError("synthetic-query")

        download.content.iter_any = chunks
        with (
            patch("asyncio.sleep", AsyncMock()),
            pytest.raises(
                ServiceValidationError, match="Failed to fetch video"
            ) as error,
        ):
            await processor.add_video(
                "https://example.invalid/clip.mp4?token=synthetic-query", ""
            )

        ffmpeg.assert_not_awaited()
        assert not list(tmp_path.iterdir())
        assert "synthetic-query" not in str(error.value) + caplog.text

    async def test_video_retry_replaces_partial_download(
        self, processor, download, tmp_path
    ):
        async def partial():
            yield b"unfinished"
            raise ConnectionError

        failed = SimpleNamespace(ok=True, content=SimpleNamespace(iter_any=partial))
        processor.session.get.side_effect = [
            _AsyncResponseContext(failed),
            _AsyncResponseContext(download),
        ]
        clip = tmp_path / "clip.mp4"
        await processor._fetch(
            "https://example.invalid/a.mp4", str(clip), retry_delay=0
        )
        assert clip.read_bytes() == b"abcdef"

    async def test_cancel_during_download_removes_partial_clip(
        self, processor, ffmpeg, download, tmp_path
    ):
        started = asyncio.Event()

        async def chunks():
            yield b"partial"
            started.set()
            await asyncio.Event().wait()

        download.content.iter_any = chunks
        job = asyncio.create_task(
            processor.add_video("https://example.invalid/a.mp4", "")
        )
        await asyncio.wait_for(started.wait(), 2)
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        ffmpeg.assert_not_awaited()
        assert not list(tmp_path.iterdir())

    async def test_launch_failure_removes_clip(
        self, processor, ffmpeg, download, tmp_path
    ):
        ffmpeg.side_effect = FileNotFoundError("ffmpeg")
        with pytest.raises(ServiceValidationError, match="ffmpeg"):
            await processor.add_video("https://example.invalid/clip.mp4", "")
        assert not list(tmp_path.iterdir())

    @pytest.mark.parametrize(
        ("returncode", "missing_stdout", "error"),
        [
            (0, False, "No frames extracted"),
            (0, True, "stdout not available"),
            (1, False, "return code 1"),
        ],
    )
    async def test_invalid_ffmpeg_output(
        self, processor, ffmpeg, returncode, missing_stdout, error
    ):
        ffmpeg.return_value.returncode = returncode
        if missing_stdout:
            ffmpeg.return_value.stdout = None
        with pytest.raises(ServiceValidationError, match=error):
            await processor.add_video("/tmp/local.mp4", "")
        processor.client.add_frame.assert_not_called()

    @pytest.mark.parametrize("failure", [TimeoutError, asyncio.CancelledError, OSError])
    async def test_interrupted_video_stops_process_and_removes_clip(
        self, processor, ffmpeg, download, tmp_path, failure
    ):
        process = ffmpeg.return_value
        process.returncode = None
        process.stdout.read.side_effect = failure
        expected = (
            failure if failure is asyncio.CancelledError else ServiceValidationError
        )
        with pytest.raises(expected):
            await processor.add_video("https://example.invalid/clip.mp4", "")

        process.kill.assert_called_once()
        process.communicate.assert_awaited_once()
        processor.client.add_frame.assert_not_called()
        assert not list(tmp_path.iterdir())

    async def test_ffmpeg_timeout_covers_wait_after_eof(self, processor, ffmpeg):
        process = ffmpeg.return_value
        process.returncode = None
        process.wait.side_effect = asyncio.Event().wait
        with (
            patch("custom_components.llmvision.media_handlers._FFMPEG_TIMEOUT", 0),
            pytest.raises(ServiceValidationError, match="timed out"),
        ):
            await asyncio.wait_for(processor.add_video("/tmp/clip.mp4", ""), 2)

        process.wait.assert_awaited_once()
        process.kill.assert_called_once()
        process.communicate.assert_awaited_once()

    async def test_video_failure_cancels_and_joins_other_clips(self, processor):
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def process(video_path, **kwargs):
            if video_path == "bad.mp4":
                await started.wait()
                raise ServiceValidationError("failed clip")
            try:
                started.set()
                await asyncio.Event().wait()
            finally:
                stopped.set()

        processor.add_video = process
        with pytest.raises(ServiceValidationError, match="failed clip"):
            await asyncio.wait_for(
                processor.add_videos(
                    ["bad.mp4", "other.mp4"], [], 2, 128, False, False
                ),
                2,
            )
        assert stopped.is_set()

    @pytest.mark.asyncio
    async def test_add_videos_processes_event_ids(self, processor):
        """add_videos should convert event ids into Frigate clip URLs."""
        processor.add_video = AsyncMock()

        paths = ["/tmp/local.mp4"]
        result = await processor.add_videos(
            video_paths=paths,
            event_ids=["abc123"],
            max_frames=2,
            target_width=128,
            include_filename=False,
            expose_images=False,
        )

        assert paths == ["/tmp/local.mp4"]
        assert result is processor.client
        assert processor.add_video.await_count == 2
        assert any(
            call.kwargs["video_path"] == "/api/frigate/notifications/abc123/clip.mp4"
            for call in processor.add_video.await_args_list
        )

    @pytest.mark.asyncio
    async def test_add_streams_delegates_to_record(self, processor):
        """add_streams should proxy to record when image entities are present."""
        processor.record = AsyncMock()

        result = await processor.add_streams(
            image_entities=["camera.front"],
            duration=5,
            max_frames=2,
            target_width=128,
            include_filename=False,
            expose_images=False,
        )

        assert result is processor.client
        processor.record.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_add_visual_data_delegates_to_add_images(self, processor):
        """add_visual_data should proxy to add_images."""
        processor.add_images = AsyncMock()

        result = await processor.add_visual_data(
            image_entities=["camera.front"],
            image_paths=["/tmp/still.jpg"],
            target_width=128,
            include_filename=False,
            expose_images=False,
        )

        assert result is processor.client
        processor.add_images.assert_awaited_once()
