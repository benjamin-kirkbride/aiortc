from aiortc.codecs import get_decoder, get_encoder
from aiortc.codecs.opus import (
    OPUS_DEFAULT_BITRATE,
    OPUS_MAX_BITRATE,
    OPUS_MIN_BITRATE,
    OpusDecoder,
    OpusEncoder,
)
from aiortc.jitterbuffer import JitterFrame
from aiortc.rtcrtpparameters import RTCRtpCodecParameters

from .codecs import CodecTestCase

OPUS_CODEC = RTCRtpCodecParameters(
    mimeType="audio/opus", clockRate=48000, channels=2, payloadType=100
)
OPUS_PAYLOAD = b"\xfc\xff\xfe"


class OpusTest(CodecTestCase):
    def test_decoder(self) -> None:
        decoder = get_decoder(OPUS_CODEC)
        self.assertIsInstance(decoder, OpusDecoder)

        frames = decoder.decode(JitterFrame(data=OPUS_PAYLOAD, timestamp=0))
        self.assertEqual(len(frames), 1)
        frame = frames[0]
        self.assertAudioFrame(
            frame,
            data=b"\x00" * 4 * 960,
            layout="stereo",
            pts=0,
            samples=960,
            sample_rate=48000,
        )

    def test_encoder_mono_8khz(self) -> None:
        encoder = get_encoder(OPUS_CODEC)
        self.assertIsInstance(encoder, OpusEncoder)

        output = [
            encoder.encode(frame)
            for frame in self.create_audio_frames(
                layout="mono", sample_rate=8000, count=3
            )
        ]
        self.assertEqual(
            output,
            [
                ([], None),  # No output due to buffering.
                ([OPUS_PAYLOAD], 0),
                ([OPUS_PAYLOAD], 960),
            ],
        )

    def test_encoder_stereo_8khz(self) -> None:
        encoder = get_encoder(OPUS_CODEC)
        self.assertIsInstance(encoder, OpusEncoder)

        output = [
            encoder.encode(frame)
            for frame in self.create_audio_frames(
                layout="stereo", sample_rate=8000, count=3
            )
        ]
        self.assertEqual(
            output,
            [
                ([], None),  # No output due to buffering.
                ([OPUS_PAYLOAD], 0),
                ([OPUS_PAYLOAD], 960),
            ],
        )

    def test_encoder_stereo_48khz(self) -> None:
        encoder = get_encoder(OPUS_CODEC)
        self.assertIsInstance(encoder, OpusEncoder)

        frames = self.create_audio_frames(layout="stereo", sample_rate=48000, count=2)

        # first frame
        payloads, timestamp = encoder.encode(frames[0])
        self.assertEqual(payloads, [OPUS_PAYLOAD])
        self.assertEqual(timestamp, 0)

        # second frame
        payloads, timestamp = encoder.encode(frames[1])
        self.assertEqual(timestamp, 960)

    def test_encoder_pack(self) -> None:
        encoder = get_encoder(OPUS_CODEC)
        self.assertTrue(isinstance(encoder, OpusEncoder))

        packet = self.create_packet(payload=OPUS_PAYLOAD, pts=1)
        payloads, timestamp = encoder.pack(packet)
        self.assertEqual(payloads, [OPUS_PAYLOAD])
        self.assertEqual(timestamp, 48)

    def test_roundtrip(self) -> None:
        self.roundtrip_audio(OPUS_CODEC, layout="stereo", sample_rate=48000)

    def test_roundtrip_with_loss(self) -> None:
        self.roundtrip_audio(OPUS_CODEC, layout="stereo", sample_rate=48000, drop=[1])

    def test_encoder_default(self) -> None:
        encoder = OpusEncoder()
        self.assertEqual(encoder.codec.bit_rate, OPUS_DEFAULT_BITRATE)
        self.assertEqual(encoder.codec.options, {"application": "voip"})

    def test_encoder_custom_bitrate(self) -> None:
        encoder = OpusEncoder({"maxaveragebitrate": 128000})
        self.assertEqual(encoder.codec.bit_rate, 128000)

    def test_encoder_custom_application(self) -> None:
        encoder = OpusEncoder({"application": "audio"})
        self.assertEqual(encoder.codec.options, {"application": "audio"})

    def test_encoder_bitrate_clamping(self) -> None:
        encoder_low = OpusEncoder({"maxaveragebitrate": 1000})
        self.assertEqual(encoder_low.codec.bit_rate, OPUS_MIN_BITRATE)

        encoder_high = OpusEncoder({"maxaveragebitrate": 999999})
        self.assertEqual(encoder_high.codec.bit_rate, OPUS_MAX_BITRATE)

    def test_encoder_lowdelay_application(self) -> None:
        encoder = OpusEncoder({"application": "lowdelay"})
        self.assertEqual(encoder.codec.options, {"application": "lowdelay"})

    def test_encoder_invalid_application(self) -> None:
        encoder = OpusEncoder({"application": "invalid"})
        self.assertEqual(encoder.codec.options, {"application": "voip"})

    def test_encoder_via_get_encoder_with_parameters(self) -> None:
        codec = RTCRtpCodecParameters(
            mimeType="audio/opus",
            clockRate=48000,
            channels=2,
            payloadType=100,
            parameters={"maxaveragebitrate": 192000, "application": "audio"},
        )
        encoder = get_encoder(codec)
        self.assertIsInstance(encoder, OpusEncoder)
        self.assertEqual(encoder.codec.bit_rate, 192000)
        self.assertEqual(encoder.codec.options, {"application": "audio"})
