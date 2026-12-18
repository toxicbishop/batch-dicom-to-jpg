import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pydicom
from PIL import Image
from pydicom.dataset import FileDataset, FileMetaDataset
from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage, generate_uid
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "convert-dcm-to-jpg.py"


def _load_converter():
    spec = importlib.util.spec_from_file_location("convert_dcm_to_jpg", SCRIPT_PATH)
    module = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(module)
    return module


converter = _load_converter()


def _make_dicom(
    path: Path,
    pixels: np.ndarray,
    photometric: str = "MONOCHROME2",
    rescale_slope: float | None = None,
    rescale_intercept: float | None = None,
    window_center=None,
    window_width=None,
) -> Path:
    file_meta = FileMetaDataset()
    file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
    file_meta.MediaStorageSOPInstanceUID = generate_uid()
    file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    file_meta.ImplementationClassUID = generate_uid()

    ds = FileDataset(str(path), {}, file_meta=file_meta, preamble=b"\x00" * 128)
    ds.SOPClassUID = file_meta.MediaStorageSOPClassUID
    ds.SOPInstanceUID = file_meta.MediaStorageSOPInstanceUID
    ds.Modality = "CT"
    ds.PhotometricInterpretation = photometric

    is_rgb_like = photometric in {"RGB", "YBR_FULL", "YBR_FULL_422", "YBR_PARTIAL_422"}
    if is_rgb_like:
        if pixels.ndim == 4:
            ds.NumberOfFrames = pixels.shape[0]
            ds.Rows, ds.Columns, ds.SamplesPerPixel = pixels.shape[1], pixels.shape[2], pixels.shape[3]
        else:
            ds.Rows, ds.Columns, ds.SamplesPerPixel = pixels.shape[0], pixels.shape[1], pixels.shape[2]
        ds.PlanarConfiguration = 0
    else:
        if pixels.ndim == 3:
            ds.NumberOfFrames = pixels.shape[0]
            ds.Rows, ds.Columns = pixels.shape[1], pixels.shape[2]
        else:
            ds.Rows, ds.Columns = pixels.shape[0], pixels.shape[1]
        ds.SamplesPerPixel = 1

    if pixels.dtype == np.uint8:
        ds.BitsAllocated = 8
        ds.BitsStored = 8
        ds.HighBit = 7
        ds.PixelRepresentation = 0
    elif pixels.dtype == np.uint16:
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
    elif pixels.dtype == np.int16:
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 1
    else:
        raise ValueError(f"Unsupported test dtype: {pixels.dtype}")

    if rescale_slope is not None:
        ds.RescaleSlope = rescale_slope
    if rescale_intercept is not None:
        ds.RescaleIntercept = rescale_intercept
    if window_center is not None:
        ds.WindowCenter = window_center
    if window_width is not None:
        ds.WindowWidth = window_width

    ds.PixelData = pixels.tobytes()
    path.parent.mkdir(parents=True, exist_ok=True)
    ds.save_as(str(path), enforce_file_format=True)
    return path


def test_is_color_variants():
    for photometric in ["RGB", "YBR_FULL", "YBR_FULL_422", "YBR_PARTIAL_422"]:
        ds = pydicom.Dataset()
        ds.PhotometricInterpretation = photometric
        assert converter.is_color(ds) is True

    for photometric in ["MONOCHROME1", "MONOCHROME2", ""]:
        ds = pydicom.Dataset()
        if photometric:
            ds.PhotometricInterpretation = photometric
        assert converter.is_color(ds) is False


def test_get_windowed_image_monochrome2_rescales_and_windows():
    pixels = np.array([[0, 1024], [1064, 2000]], dtype=np.int16)
    ds = pydicom.Dataset()
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.RescaleSlope = 1.0
    ds.RescaleIntercept = -1024.0
    ds.WindowCenter = 40.0
    ds.WindowWidth = 400.0

    out = converter.get_windowed_image(ds, pixels)
    assert out.dtype == np.uint8
    assert out.shape == (2, 2)
    assert out[0, 0] == 0
    assert out[1, 1] == 255
    assert 0 < out[0, 1] < out[1, 0] < 255


def test_get_windowed_image_monochrome1_inverts():
    pixels = np.array([[0, 255]], dtype=np.uint8)
    ds_m1 = pydicom.Dataset()
    ds_m1.PhotometricInterpretation = "MONOCHROME1"
    ds_m2 = pydicom.Dataset()
    ds_m2.PhotometricInterpretation = "MONOCHROME2"

    out_m1 = converter.get_windowed_image(ds_m1, pixels)
    out_m2 = converter.get_windowed_image(ds_m2, pixels)

    assert out_m2[0, 0] == 0 and out_m2[0, 1] == 255
    assert out_m1[0, 0] == 255 and out_m1[0, 1] == 0


def test_get_windowed_image_uniform_returns_zeros():
    pixels = np.full((4, 4), 120, dtype=np.uint16)
    ds = pydicom.Dataset()
    ds.PhotometricInterpretation = "MONOCHROME2"

    out = converter.get_windowed_image(ds, pixels)
    assert np.array_equal(out, np.zeros((4, 4), dtype=np.uint8))


def test_get_windowed_image_multivalue_window_fallback():
    pixels = np.array([[0, 50], [100, 200]], dtype=np.uint16)
    ds = pydicom.Dataset()
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.WindowCenter = [40, 300]
    ds.WindowWidth = [400, 1500]

    out = converter.get_windowed_image(ds, pixels)
    assert out.dtype == np.uint8
    assert out.shape == (2, 2)


def test_dcm2jpg_grayscale_single_frame(tmp_path: Path):
    pixels = np.arange(16, dtype=np.uint8).reshape(4, 4) * 16
    dcm_path = _make_dicom(tmp_path / "gray.dcm", pixels, photometric="MONOCHROME2")
    out_jpg = tmp_path / "gray.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg), quality=90)
    assert out_jpg.exists()
    with Image.open(out_jpg) as img:
        assert img.mode == "L"
        assert img.size == (4, 4)


def test_dcm2jpg_rgb_single_frame(tmp_path: Path):
    pixels = np.zeros((4, 6, 3), dtype=np.uint8)
    pixels[..., 0] = 250
    dcm_path = _make_dicom(tmp_path / "rgb.dcm", pixels, photometric="RGB")
    out_jpg = tmp_path / "rgb.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg))
    assert out_jpg.exists()
    with Image.open(out_jpg) as img:
        assert img.mode == "RGB"
        assert img.size == (6, 4)


def test_dcm2jpg_ybr_full_single_frame(tmp_path: Path):
    pixels = np.full((4, 4, 3), 128, dtype=np.uint8)
    dcm_path = _make_dicom(tmp_path / "ybr.dcm", pixels, photometric="YBR_FULL")
    out_jpg = tmp_path / "ybr.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg))
    assert out_jpg.exists()
    with Image.open(out_jpg) as img:
        assert img.mode == "RGB"
        assert img.size == (4, 4)


def test_dcm2jpg_multiframe_grayscale(tmp_path: Path):
    pixels = np.stack([
        np.full((4, 4), 10, dtype=np.uint8),
        np.full((4, 4), 100, dtype=np.uint8),
        np.full((4, 4), 200, dtype=np.uint8),
    ])
    dcm_path = _make_dicom(tmp_path / "cine.dcm", pixels, photometric="MONOCHROME2")
    out_jpg = tmp_path / "cine.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg))
    for idx in range(3):
        frame_file = tmp_path / f"cine-frame-{idx:04d}.jpg"
        assert frame_file.exists()
        with Image.open(frame_file) as img:
            assert img.mode == "L"
            assert img.size == (4, 4)


def test_dcm2jpg_single_frame_with_unit_frame_axis(tmp_path: Path):
    pixels = np.arange(16, dtype=np.uint8).reshape(1, 4, 4) * 10
    dcm_path = _make_dicom(tmp_path / "unit_frame.dcm", pixels, photometric="MONOCHROME2")
    out_jpg = tmp_path / "unit_frame.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg))
    assert out_jpg.exists()
    with Image.open(out_jpg) as img:
        assert img.mode == "L"
        assert img.size == (4, 4)


@pytest.mark.parametrize("photometric", ["RGB", "YBR_FULL"])
def test_dcm2jpg_multiframe_color(tmp_path: Path, photometric: str):
    pixels = np.full((3, 4, 6, 3), 128, dtype=np.uint8)
    dcm_path = _make_dicom(tmp_path / "color_cine.dcm", pixels, photometric=photometric)
    out_jpg = tmp_path / "color_cine.jpg"

    converter.dcm2jpg(str(dcm_path), str(out_jpg))
    for idx in range(3):
        frame_file = tmp_path / f"color_cine-frame-{idx:04d}.jpg"
        assert frame_file.exists()
        with Image.open(frame_file) as img:
            assert img.mode == "RGB"
            assert img.size == (6, 4)


def test_dcm2jpg_missing_pixel_data_raises(tmp_path: Path):
    ds = FileDataset(str(tmp_path / "nopix.dcm"), {}, preamble=b"\x00" * 128)
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.SOPClassUID = SecondaryCaptureImageStorage
    ds.SOPInstanceUID = generate_uid()
    ds.save_as(str(tmp_path / "nopix.dcm"), enforce_file_format=True)

    with pytest.raises(ValueError, match="does not contain pixel data"):
        converter.dcm2jpg(str(tmp_path / "nopix.dcm"), str(tmp_path / "nopix.jpg"))


def test_dcm2jpg_creates_missing_parent_dir(tmp_path: Path):
    pixels = np.arange(16, dtype=np.uint8).reshape(4, 4)
    dcm_path = _make_dicom(tmp_path / "in.dcm", pixels)
    nested_out = tmp_path / "nested" / "dir" / "out.jpg"

    converter.dcm2jpg(str(dcm_path), str(nested_out))
    assert nested_out.exists()


def test_find_dcm_files_filters_extensions(tmp_path: Path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "a.dcm").write_bytes(b"")
    (tmp_path / "b.IMA").write_bytes(b"")
    (tmp_path / "c.dicom").write_bytes(b"")
    (tmp_path / "sub" / "IM0001").write_bytes(b"")
    (tmp_path / "notes.txt").write_bytes(b"")
    (tmp_path / "preview.jpg").write_bytes(b"")

    found = {p.name for p in converter.find_dcm_files(tmp_path)}
    assert found == {"a.dcm", "b.IMA", "c.dicom", "IM0001"}


def test_process_single_task_sanitizes_underscores_and_preserves_subdirs(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    dcm_path = _make_dicom(
        in_dir / "patient_01" / "scan_slice_1.dcm",
        np.arange(16, dtype=np.uint8).reshape(4, 4),
    )

    res = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, True, str(in_dir)))
    assert res["status"] == "success"
    expected = out_dir / "patient-01" / "scan-slice-1.jpg"
    assert expected.exists()


def test_process_single_task_flatten(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    dcm_path = _make_dicom(
        in_dir / "patient_01" / "scan_1.dcm",
        np.arange(16, dtype=np.uint8).reshape(4, 4),
    )

    res = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, False, str(in_dir)))
    assert res["status"] == "success"
    assert (out_dir / "scan-1.jpg").exists()
    assert not (out_dir / "patient-01").exists()


def test_process_single_task_skips_existing_single_frame_unless_overwrite(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    dcm_path = _make_dicom(in_dir / "scan.dcm", np.arange(16, dtype=np.uint8).reshape(4, 4))

    first = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, True, str(in_dir)))
    second = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, True, str(in_dir)))
    third = converter.process_single_task((str(dcm_path), str(out_dir), 95, True, True, str(in_dir)))

    assert first["status"] == "success"
    assert second["status"] == "skipped"
    assert third["status"] == "success"


def test_process_single_task_skips_existing_multiframe_unless_overwrite(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    pixels = np.full((2, 4, 4), 100, dtype=np.uint8)
    dcm_path = _make_dicom(in_dir / "cine_clip.dcm", pixels)

    first = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, True, str(in_dir)))
    second = converter.process_single_task((str(dcm_path), str(out_dir), 95, False, True, str(in_dir)))
    third = converter.process_single_task((str(dcm_path), str(out_dir), 95, True, True, str(in_dir)))

    assert first["status"] == "success"
    assert (out_dir / "cine-clip-frame-0000.jpg").exists()
    assert second["status"] == "skipped"
    assert third["status"] == "success"


def test_process_single_task_corrupt_file_returns_error(tmp_path: Path):
    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    in_dir.mkdir(parents=True)
    bad_dcm = in_dir / "corrupt.dcm"
    bad_dcm.write_bytes(b"not a valid dicom")

    res = converter.process_single_task((str(bad_dcm), str(out_dir), 95, False, True, str(in_dir)))
    assert res["status"] == "error"
    assert res["path"] == str(bad_dcm)


def test_run_batch_zero_elapsed_time_no_zerodivision(tmp_path: Path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    in_dir = tmp_path / "in"
    out_dir = tmp_path / "out"
    _make_dicom(in_dir / "sample.dcm", np.arange(16, dtype=np.uint8).reshape(4, 4))

    monkeypatch.setattr(converter.time, "time", lambda: 1000.0)
    monkeypatch.setattr(converter, "ProcessPoolExecutor", ThreadPoolExecutor)

    converter.run_batch(in_dir, out_dir, workers=1, quality=95, flatten=False, overwrite=False)
    assert (out_dir / "sample.jpg").exists()


def test_cli_batch_and_error_log(tmp_path: Path):
    in_dir = tmp_path / "dicoms"
    out_dir = tmp_path / "jpgs"
    _make_dicom(in_dir / "sub_a" / "good_1.dcm", np.arange(16, dtype=np.uint8).reshape(4, 4))
    (in_dir / "bad.dcm").write_bytes(b"corrupt")

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "-i", str(in_dir), "-o", str(out_dir), "-w", "1"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert (out_dir / "sub-a" / "good-1.jpg").exists()
    log_file = out_dir / "conversion-errors.log"
    assert log_file.exists()
    assert "bad.dcm" in log_file.read_text(encoding="utf-8")


def test_cli_single_file_creates_nested_parent_dir(tmp_path: Path):
    in_dcm = _make_dicom(tmp_path / "single.dcm", np.arange(16, dtype=np.uint8).reshape(4, 4))
    out_jpg = tmp_path / "nested" / "single.jpg"

    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), str(in_dcm), str(out_jpg)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_jpg.exists()
