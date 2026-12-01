# podcast-editor

Transcript-driven podcast video editor. User docs: README.md (workflow, folder convention, transcript format).

- Entry point `./pod` → `podedit/cli.py`. Python 3.12 venv in `.venv/` (mlx-whisper needs ≤3.12-era wheels; system python is 3.14).
- `work/transcript.json` is the source of truth for timings; `transcript.md` holds none. Edits are recovered by aligning
  the markdown against the JSON word list (`doc.diff_edit` → `align.opcodes`), anchored on speaker lines.
- `cuts[i]` is the boundary before `words[i]` (`cuts[len(words)]` after the last); `None` = not cleanly cuttable (`‿` in the markdown).
- Cut points are video frame boundaries inside the quiet stretch, chosen at transcribe time (`analysis.cut_dict`, grid =
  highest camera fps, or 1 ms for audio-only). Keep ranges are frames and audio sample ranges derive from them; keep it
  that way or A/V drifts (`test_av_sync_survives_many_cuts`).
- Tracks are grouped per person by file stem; `audio_source` in transcript.json says whose sound is used
  (`transcribe.audio_sources`). Audio/video start-time offsets are compensated via `media.offset_filter`.
- Default `speaker` layout: cameras are fit to the canvas and hstacked into a strip; after the frame `select`, a
  `crop` whose x is a per-frame expression of `n` picks the camera (`shots.crop_x_expr`). Shots are in output frames.
- `check`/`render` also write `output/<episode>.transcript.md`: kept words timed on the rendered video's clock
  (intro included) via `timeline.Clock`, for show notes/chapters. transcript.md times stay original-recording times.
- Tests: `.venv/bin/python -m pytest` (uses real ffmpeg on tiny lavfi media; Whisper is faked). CRAP gate: `tools/crap.py` (see README).
- Media lives outside the repo: `$PODEDIT_HOME` (default `~/Movies/podcast-editor`) holds `episodes/` and `templates/`
  (`paths.data_home`). Tests get a temp home from an autouse fixture in `tests/conftest.py`; never point a test at the real one.

## Mutation testing (slow pass)

`./mutation` runs mutmut (config: `[tool.mutmut]` in pyproject.toml, which lists the mutated files and why the rest
are excluded). Incremental: only mutants whose function or covering tests changed are re-run; `rm -rf reports/mutation`
for a cold run (7.5 min quiet, ~33 min with other jobs running). Output: `reports/mutation/summary.txt` (per-file), `results.txt` (every
mutant); `.venv/bin/mutmut show <name>` prints one. The sandbox is `reports/mutation/mutants/` (gitignored).

- Safety: `./mutation` sets `PODEDIT_HOME` to an empty temp dir, conftest redirects every test, and `paths.py` is
  never mutated. Don't add `paths.py` or `cli.py` to the list.
- I/O inside mutated files (ffmpeg/ffprobe, Whisper, episode files) sits in `# pragma: no mutate` regions
  (render.py: `# pragma: no mutate block` after each I/O def's colon, which excludes that one function, so a
  function added later is still mutated);
  tests marked `@pytest.mark.ffmpeg` (encode/decode, slow) are skipped. Mark new tests that run ffmpeg the same way.
- `HYPOTHESIS_PROFILE=mutation` (set by the script): no deadline (trampolines + load blew the 200 ms deadline and
  aborted the stats run), derandomized and no example DB, so verdicts are repeatable.
- "no tests" = only ffmpeg-marked tests reach that code. Timeouts count as kills; the limit is deliberately generous.
- Compare per-file scores and the survivor list in `mutation-baseline.txt`, not the composite. A scoped run says
  nothing about code edited after it.

**Baseline 2026-11-30**, cold, mutmut 3.9.0, 2,740 mutants on the 12 files below (83.2% composite, list-dependent). Re-run cold after the render.py pragmas
moved onto each I/O def: same mutants and survivors; only which mutant came out "suspicious" (flaky under load)
moved, so treat a one-point move from a suspicious mutant as noise:

| file | score | mutants | survived | no tests | timeout |
|---|---|---|---|---|---|
| align.py | 93.1% | 204 | 14 | 0 | 4 |
| analysis.py | 90.9% | 439 | 40 | 0 | 0 |
| doc.py | 87.8% | 368 | 45 | 0 | 0 |
| edl.py | 95.5% | 286 | 12 (+1 suspicious) | 0 | 4 |
| loudness.py | 91.0% | 67 | 6 | 0 | 0 |
| media.py | 95.3% | 171 | 8 | 0 | 0 |
| render.py | 69.4% | 624 | 190 (+1 suspicious) | 0 | 0 |
| shots.py | 95.7% | 141 | 6 | 0 | 0 |
| splice.py | 83.0% | 159 | 27 | 0 | 0 |
| text.py | 94.1% | 17 | 1 | 0 | 0 |
| timeline.py | 100.0% | 101 | 0 | 0 | 0 |
| transcribe.py | 33.7% | 163 | 16 (+1 suspicious) | 91 | 0 |

Not yet triaged (survivors are unexamined, not assumed equivalent):
- render.py: most survivors are ffmpeg argument/filter strings in `still_video`, `build_graph`, `mix_command`,
  `encoder_args`, `segment_chains` (intro/outro), `tiled_video`, whose only end-to-end checks are ffmpeg-marked.
  `big_cut_problems` (20) is logic: the `>` vs `>=` share boundary and the whole-episode Problem's span survive.
- transcribe.py: `whisper_words`, `track_info`, `same_words` have no fast test at all (91 "no tests");
  `audio_sources` (whose sound is used) has 8 survivors.
- doc.apply_opcodes (18): the anchor-word choice for inserted text; splice.envelope/splice_stream (24): fade shape.
