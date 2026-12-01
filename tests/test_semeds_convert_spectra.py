from pathlib import Path

from zuy.semeds.pipelines.convert_spectra import convert_gli_txt_spectra_to_msa


def test_converts_mixed_case_spectrum_and_leaves_acquisition_notes(tmp_path: Path) -> None:
    spectrum = tmp_path / "1.Txt"
    content = "#FORMAT : EMSA/MAS Spectral Data File\n#SIGNALTYPE : EDS\n#SPECTRUM :\n0, 1\n"
    spectrum.write_text(content, encoding="utf-8")
    notes = tmp_path / "1(1).txt"
    notes_bytes = b"Stage.Tilt: 0.00 \xb0\r\n"
    notes.write_bytes(notes_bytes)

    convert_gli_txt_spectra_to_msa(tmp_path)

    assert (tmp_path / "1.msa").read_text(encoding="utf-8") == content
    assert (tmp_path / "1.bak").read_text(encoding="utf-8") == content
    assert notes.read_bytes() == notes_bytes
    assert not (tmp_path / "1(1).msa").exists()
