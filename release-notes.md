## [1.3.2] - 2026-12-18

### Fixed

- Update the synthesizer frequency for ESP to 457.763671875,
  and mark the 400 Hz as deprecated.

## [1.3.1] - 2026-12-10

### Fixed
- v-1 and v1 decodes search for the preamble tone (F0 / F63) only within
  `DET_FREQ_SEARCH_HZ` (12 kHz) of the preamble detection, and v1 looks for F0
  only at the F63 offsets real chipsets produce. Previously the whole band was
  searched, so a stronger concurrent packet, or the receiver's own DC leakage,
  could capture the decode.
- v-1 decodes whose codeword is all zeros are rejected (reason `all_zero`).
  DC leakage read as an unmodulated tone produced phantom `ntw_id` 0 packets.

## [1.3.0] - 2026-11-12

### Added
- v1 decode results carry the header and PDU codewords as received, before RS
  correction, and the corrected symbol positions
