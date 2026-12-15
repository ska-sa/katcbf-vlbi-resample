################################################################################
# Copyright (c) 2024-2026, National Research Foundation (SARAO)
#
# Licensed under the BSD 3-Clause License (the "License"); you may not use
# this file except in compliance with the License. You may obtain a copy
# of the License at
#
#   https://opensource.org/licenses/BSD-3-Clause
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
################################################################################

"""Tests for :mod:`katcbf_vlbi_resample.resample."""

from fractions import Fraction

import cupy as cp
import pytest
import xarray as xr
from astropy.time import Time

from katcbf_vlbi_resample.parameters import ResampleParameters
from katcbf_vlbi_resample.resample import (
    IFFT,
    ClipTime,
    Resample,
    _hilbert_coeff_win,
    _smear_missing_data,
    _split_sidebands,
)
from katcbf_vlbi_resample.utils import as_cupy, concat_time, divup, roundup

from . import SimpleStream, complex_random

FIR_TAPS = 7201
HILBERT_TAPS = 201
TIME_SIZE = 54321
TIME_BIAS = 12345


def test_smear_missing_data(xp) -> None:
    """Verify that each output is marked if its time window contains missing input."""
    missing = xr.DataArray(
        xp.array(
            [
                [True, False],
                [False, False],
                [False, False],
                [False, True],
                [False, False],
                [True, False],
            ]
        ),
        # Make `time` the first axis to verify _smear_missing_data does not
        # assume `time` is the last axis.
        dims=("time", "pol"),
    )

    # NOTE: `filter_width` is chosen to ensure a gap of unaffected data between
    # two missing input values.
    actual = _smear_missing_data(missing, filter_width=3)

    expected = xr.DataArray(
        xp.array(
            [
                [True, False],
                [False, True],
                [False, True],
                [True, True],
            ]
        ),
        dims=missing.dims,
    )
    xr.testing.assert_equal(actual, expected)


@pytest.mark.parametrize("filter_width", [-1, 0, 65536])
def test_smear_missing_data_invalid_width(xp, filter_width: int) -> None:
    """Verify that invalid filter widths raise ValueError."""
    missing = xr.DataArray(xp.zeros(5, dtype=bool), dims=("time",))
    with pytest.raises(ValueError):
        _smear_missing_data(missing, filter_width=filter_width)


@pytest.mark.parametrize("nan_time_index", [0, TIME_SIZE // 2, TIME_SIZE - 1])
def test_split_sidebands_nan_handling(xp, nan_time_index: int) -> None:
    """Confirm output windows containing a missing sample should be NaN."""
    # NOTE: The input data is one-dimensional as _split_sidebands operates
    # in the time dimension. Multidimensional data is verified in other tests.
    rng = xp.random.default_rng(seed=1)
    data = xr.DataArray(
        complex_random(lambda: rng.uniform(-1.0, 1.0, TIME_SIZE).astype(xp.float32)),
        dims=("time",),
        attrs={"time_bias": TIME_BIAS},
    )

    coeff = _hilbert_coeff_win(HILBERT_TAPS)
    if xp is cp:
        coeff = as_cupy(coeff, blocking=True)
    reference = _split_sidebands(data, coeff)

    data_with_nan = data.copy()
    data_with_nan.data[nan_time_index] = xp.nan + 1j * xp.nan
    actual = _split_sidebands(data_with_nan, coeff)

    # Manually calculate affected data and update `reference` data
    trim = HILBERT_TAPS // 2
    out_time = TIME_SIZE - (HILBERT_TAPS - 1)
    assert actual.dims == ("sideband", "time")
    assert list(actual.coords["sideband"].values) == ["lsb", "usb"]
    assert actual.attrs["time_bias"] == TIME_BIAS + trim

    expected_nan = xp.zeros((out_time,), dtype=bool)
    # NOTE: Clamp start and stop indices to account for arbitrary `nan_time_index`.
    # This is due to :func:`scipy.signal.convolve` being called with `mode="valid"`.
    start = max(0, nan_time_index - HILBERT_TAPS + 1)
    stop = min(out_time, nan_time_index + 1)
    expected_nan[start:stop] = True

    expected = reference.where(~xr.DataArray(expected_nan, dims=("time",)))
    xr.testing.assert_allclose(actual, expected, atol=1e-5)


class TestClipTime:
    """Test :class:`.ClipTime`."""

    @pytest.fixture
    def orig(self, xp, time_base: Time, time_scale: Fraction) -> SimpleStream[xr.DataArray]:
        """Input stream."""
        data = xr.DataArray(
            xp.arange(1000, 50000, 100),
            dims=("time",),
            attrs={"time_bias": 50},
        )
        return SimpleStream.factory(time_base, time_scale, data, 10)

    @pytest.mark.parametrize(
        "start,stop,time_bias,n",
        [
            (0, 10000, 50, 490),  # Start and stop span the whole data range
            (None, None, 50, 490),  # No start or stop
            (170, 290, 170, 120),  # Start and stop aligned to chunks
            (173, 298, 173, 125),  # Stop and stop not aligned to chunks
        ],
    )
    async def test_overlap(
        self,
        xp,
        orig: SimpleStream[xr.DataArray],
        start: int | None,
        stop: int | None,
        time_bias: int,
        n: int,
    ) -> None:
        """Test where selected range overlaps the data."""
        clip = ClipTime(orig, start, stop)
        assert clip.time_base == orig.time_base
        assert clip.time_scale == orig.time_scale
        chunks = [chunk async for chunk in clip]
        next_time_bias = time_bias
        for chunk in chunks:
            assert chunk.sizes["time"]  # Empty chunks should be skipped
            assert chunk.attrs["time_bias"] == next_time_bias
            next_time_bias += chunk.sizes["time"]
        out = xr.concat(chunks, dim="time")
        assert out.sizes["time"] == n
        xp.testing.assert_array_equal(out.data, xp.arange(time_bias, time_bias + n) * 100 - 4000)

    @pytest.mark.parametrize(
        "start,stop",
        [(10, 40), (10, 50), (None, 40), (540, 1000), (550, 1000), (540, None)],
    )
    async def test_no_overlap(self, orig: SimpleStream[xr.DataArray], start: int | None, stop: int | None) -> None:
        """Test where selected range does not overlap the data."""
        clip = ClipTime(orig, start, stop)
        assert clip.time_base == orig.time_base
        assert clip.time_scale == orig.time_scale
        chunks = [chunk async for chunk in clip]
        assert not chunks

    def test_absolute_time(self, orig: SimpleStream[xr.DataArray]) -> None:
        """Test absolute times for start and stop."""
        clip = ClipTime(orig, Time("2024-07-20T12:00:02.25", scale="utc"), Time("2024-07-20T12:00:02.75", scale="utc"))
        assert clip._start == 320000
        assert clip._stop == 400000


class TestIFFT:
    """Test :class:`.IFFT`."""

    async def test(self, xp, time_base: Time, time_scale: Fraction) -> None:
        """Test normal usage."""
        rng = xp.random.default_rng(seed=1)
        channels = 32768
        spectra = 123
        time_data = complex_random(lambda: rng.uniform(-1.0, 1.0, (spectra, channels)))
        freq_data = xp.fft.fft(time_data, axis=1, norm="ortho")
        freq_data = xp.fft.fftshift(freq_data, axes=1)
        freq_data_xr = xr.DataArray(
            freq_data,
            dims=("time", "channel"),
            attrs={"time_bias": 4321},
        )
        stream = SimpleStream.factory(time_base, time_scale, freq_data_xr, 10)
        ifft = IFFT(stream)
        assert ifft.channels is None
        assert ifft.time_base == stream.time_base
        assert ifft.time_scale == stream.time_scale / channels
        out = concat_time([chunk async for chunk in ifft])
        assert out.attrs["time_bias"] == freq_data_xr.attrs["time_bias"] * channels
        xp.testing.assert_allclose(time_data.ravel(), out.data)

    def test_no_channels(self, xp, time_base: Time, time_scale: Fraction) -> None:
        """Test error handling when the input stream is not channelised."""
        data = xr.DataArray(xp.zeros(100), dims=("time",), attrs={"time_bias": 0})
        stream = SimpleStream.factory(time_base, time_scale, data)
        with pytest.raises(TypeError):
            IFFT(stream)


class TestResample:
    """Test :class:`.Resample`."""

    @pytest.fixture(params=[0.0, 8e6])
    def mixer_frequency(self, request: pytest.FixtureRequest) -> float:
        """Difference between input and output centre frequencies.

        This fixture is parametrised to test both the fast path when
        the mixer frequency is zero as well as the more general case.
        """
        return request.param

    @pytest.fixture
    def output_bandwidth(self) -> float:
        """Output bandwidth."""
        return 64e6

    @pytest.fixture
    def resample_params(self) -> ResampleParameters:
        """Resampling parameters fixture."""
        return ResampleParameters(
            fir_taps=FIR_TAPS,
            hilbert_taps=HILBERT_TAPS,
            passband=0.95,
        )

    @pytest.fixture
    def time_scale(self) -> Fraction:
        """Time scale for input stream."""
        return 1 / Fraction(107e6)

    @pytest.mark.parametrize("chunk_size", [100, 20000])
    async def test_chunk_consistency(
        self,
        xp,
        output_bandwidth: float,
        mixer_frequency: float,
        resample_params: ResampleParameters,
        time_base: Time,
        time_scale: Fraction,
        chunk_size: int,
    ) -> None:
        """Verify that results are not affected by chunk boundaries."""
        rng = xp.random.default_rng(seed=1)
        data = xr.DataArray(
            complex_random(lambda: rng.uniform(-1.0, 1.0, size=(2, TIME_SIZE)).astype(xp.float32)),
            dims=("pol", "time"),
            coords={"pol": ["h", "v"]},
            attrs={"time_bias": TIME_BIAS},
        )
        orig1 = SimpleStream.factory(time_base, time_scale, data)
        orig2 = SimpleStream.factory(time_base, time_scale, data, chunk_size)
        resample1 = Resample(output_bandwidth, mixer_frequency, resample_params, orig1)
        resample2 = Resample(output_bandwidth, mixer_frequency, resample_params, orig2)
        out1 = [chunk async for chunk in resample1]
        out2 = [chunk async for chunk in resample2]
        out1c = xr.concat(out1, dim="time")
        out2c = xr.concat(out2, dim="time")
        # TODO: the cupy version seems to need a much higher atol to pass.
        xr.testing.assert_allclose(out1c, out2c, atol=1e-5)

    async def test_gap_filled_with_nans(
        self,
        xp,
        output_bandwidth: float,
        mixer_frequency: float,
        resample_params: ResampleParameters,
        time_base: Time,
        time_scale: Fraction,
    ) -> None:
        """Verify that gaps in the input are filled with NaNs.

        Run the same processing with and without the middle chunk present, then
        check that the outputs agree where they are not NaN and that the NaNs
        are in the right places.
        """
        rng = xp.random.default_rng(seed=1)
        data = xr.DataArray(
            complex_random(lambda: rng.uniform(-1.0, 1.0, size=(2, TIME_SIZE)).astype(xp.float32)),
            dims=("pol", "time"),
            coords={"pol": ["h", "v"]},
            attrs={"time_bias": TIME_BIAS},
        )

        assert TIME_SIZE % 3 == 0, "TIME_SIZE must be divisible by 3 for this test"
        chunk_size = TIME_SIZE // 3

        orig_stream = SimpleStream.factory(time_base, time_scale, data, chunk_size)
        chunks = list(orig_stream.chunks)
        # NOTE: `orig_stream` explicitly processes with its middle chunk missing.
        # `reference_stream` processes with all chunks present and is altered afterwards.
        # This is to test the calculation of affected outputs when a chunk is missing.
        orig_stream.chunks = [chunks[0], chunks[2]]

        reference_stream = SimpleStream.factory(time_base, time_scale, data, chunk_size)
        orig_resample = Resample(output_bandwidth, mixer_frequency, resample_params, orig_stream)
        reference_resample = Resample(output_bandwidth, mixer_frequency, resample_params, reference_stream)
        orig_out = concat_time([chunk async for chunk in orig_resample])
        reference_out = concat_time([chunk async for chunk in reference_resample])

        assert orig_out.attrs["time_bias"] == reference_out.attrs["time_bias"]
        assert orig_out.sizes["time"] == reference_out.sizes["time"]

        n, d = orig_resample.ratio.as_integer_ratio()
        # Polyphase upfirdn pads the FIR to a multiple of `n`, so use its
        # effective length when finding the last output touched by the NaN.
        # See https://github.com/scipy/scipy/blob/baf5ffb143ec1b44d3ac6c5ea319bcbaafc62bda/scipy/signal/_upfirdn.py#L47
        padded_fir_taps = roundup(resample_params.fir_taps, n)

        # :func:`katcbf_vlbi_resample.utils.time_align` removes this many leading
        # samples to align it in time; the NaNs' index shifts by the same amount.
        align_trim = (orig_resample._time_bias_mod - TIME_BIAS) % d
        missing_start = chunk_size - align_trim
        missing_stop = 2 * chunk_size - align_trim

        # For an input at index i, upfirdn's full convolution output k uses it
        # when the FIR tap index k*d - i*n is in [0, padded_fir_taps). Subtract
        # `fir_discard_left` to convert from full-convolution indices into the
        # logical valid FIR output indices.
        fir_discard_left = divup(resample_params.fir_taps - n, d)
        fir_start = divup(missing_start * n, d) - fir_discard_left
        fir_stop = divup((missing_stop - 1) * n + padded_fir_taps, d) - fir_discard_left

        # Each valid Hilbert output uses hilbert_taps consecutive FIR outputs.
        # Affected FIR outputs [fir_start, fir_stop) therefore contaminate Hilbert
        # outputs from fir_start - (hilbert_taps - 1) through fir_stop - 1 (inclusive).
        expected_start = fir_start - (resample_params.hilbert_taps - 1)
        expected_stop = fir_stop

        expected_nan = xp.zeros(orig_out.sizes["time"], dtype=bool)
        expected_nan[expected_start:expected_stop] = True

        # `expected_nan` only has a "time" dimension. `xp.where` broadcasts
        # its values across the leading dimensions in `reference_out`.
        expected = xp.where(expected_nan, xp.nan, reference_out.data)
        xp.testing.assert_allclose(orig_out.data, expected, atol=1e-5)

    async def test_group_delay(
        self,
        xp,
        output_bandwidth: float,
        mixer_frequency: float,
        resample_params: ResampleParameters,
        time_base: Time,
        time_scale: Fraction,
    ) -> None:
        """Check that timestamp attributes correctly yield zero group delay."""
        # Frequencies relative to the centre frequency
        freqs = [-28e6, -18e6, 17e6, 22e6]
        n = 100000
        attrs = {"time_bias": TIME_BIAS}
        t = (xp.arange(n) + float(attrs["time_bias"])) * float(time_scale)
        tones = xp.stack([xp.exp(2j * xp.pi * f * t) for f in freqs])
        data = xr.DataArray(
            tones,
            dims=("freq", "time"),
            coords={"freq": freqs},
            attrs=attrs,
        )
        orig = SimpleStream.factory(time_base, time_scale, data)
        resample = Resample(output_bandwidth, mixer_frequency, resample_params, orig)
        out = [chunk async for chunk in resample]
        assert len(out) == 1
        for f in freqs:
            res = out[0].sel(freq=f)
            if f < -mixer_frequency:
                res = res.sel(sideband="lsb")
            else:
                res = res.sel(sideband="usb")
            # Regenerate the expected tone at the adjusted sampling rate and using
            # the updated timestamp information
            t = (xp.arange(res.sizes["time"]) + float(res.attrs["time_bias"])) * float(resample.time_scale)
            tone = xp.exp(2j * xp.pi * (f + mixer_frequency) * t)
            # Correlate to get the phase
            phase = float(xp.angle(xp.vdot(tone, res.data)))
            assert phase == pytest.approx(0.0, abs=1e-7)
