"""F0/F63 search is limited to the preamble detection, and v-1 all-zero codewords are rejected."""

import numpy as np
import reedsolo as rs
from synth_v1 import v1_signal

from hubble_satnet_decoder import constants
from hubble_satnet_decoder.decoder import decode_signal


def _vneg1_signal(data_bins, f0=-100_000.0, amplitude=0.05, start_s=0.2, total_s=1.5, seed=3):
    fs = constants.SAMPLE_RATE
    nsym = constants.samples_per_symbol
    slot = constants.slot_samples[-1]["slot"]
    rng = np.random.default_rng(seed)
    n_total = int(total_s * fs)
    sig = (rng.standard_normal(n_total) + 1j * rng.standard_normal(n_total)) * 1e-4
    t = np.arange(nsym) / fs
    start = int(start_s * fs)
    tones = [f0 if bit else None for bit in constants.PREAMBLE_BITS]
    tones += [f0 + b * constants.FREQ_STEP_VNEG1 for b in data_bins]
    for i, freq in enumerate(tones):
        if freq is not None:
            s0 = start + i * slot
            sig[s0:s0 + nsym] += amplitude * np.exp(2j * np.pi * freq * t)
    return sig.astype(np.complex64)


def _vneg1_data_bins(ntw_id, seq_num, auth_tag, len_idx=0):
    k = constants.RS_K_VNEG1[len_idx]
    n = constants.RS_N_VNEG1[len_idx]
    bits = f"{ntw_id:034b}{seq_num:010b}{auth_tag:016b}".ljust(k * 6, "0")
    msg = [int(bits[i * 6:(i + 1) * 6], 2) for i in range(k)]
    cw = list(rs.rs_encode_msg(msg, n - k, fcr=1))
    cw += [0] * (constants.DATA_LEN_VNEG1 - 3 - n)
    return [len_idx] + cw[0:8] + [len_idx] + cw[8:16] + [len_idx] + cw[16:]


def test_vneg1_packet_decodes():
    sig = _vneg1_signal(_vneg1_data_bins(0x2ABCDEF01, 345, 0xBEEF))
    packets, _, _ = decode_signal(sig)
    assert [(p["phy_ver"], p["ntw_id"], p["seq_num"]) for p in packets] == [(-1, 0x2ABCDEF01, 345)]


def test_vneg1_all_zero_codeword_is_rejected():
    sig = _vneg1_signal([0] * constants.DATA_LEN_VNEG1)
    packets, _, attempts = decode_signal(sig)
    assert packets == []
    assert "all_zero" in {a["reason"] for a in attempts}


def test_weak_v1_packet_beside_a_stronger_one_decodes():
    weak = v1_signal(channel=4, amplitude=0.02, ntw_id=0x11111111, seed=7)
    strong = v1_signal(channel=12, amplitude=0.2, ntw_id=0x22222222, seed=8)
    packets, _, _ = decode_signal(weak + strong)
    assert {p["ntw_id"] for p in packets} == {0x11111111, 0x22222222}
