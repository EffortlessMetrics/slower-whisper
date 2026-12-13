Feature: Transcribing audio into transcripts
  As a user of slower-whisper
  I want to transcribe audio files
  So that I can get text transcripts in multiple formats

  Background:
    Given a clean test project directory

  @requires_models
  Scenario: Transcribe a simple audio file
    Given a project with a mono WAV file named "hello.wav"
    When I transcribe the project with default settings
    Then a transcript JSON exists for "hello.wav"
    And the transcript records a real ASR result
    And the JSON file has schema version 2

  @requires_models
  Scenario: Transcribe with custom model configuration
    Given a project with a mono WAV file named "test.wav"
    When I transcribe the project with model "base" and language "en"
    Then a transcript JSON exists for "test.wav"
    And the transcript language is "en"
    And the transcript metadata contains model "base"

  @requires_models
  Scenario: Transcribe produces multiple output formats
    Given a project with a mono WAV file named "sample.wav"
    When I transcribe the project with default settings
    Then a transcript JSON exists for "sample.wav"
    And a transcript TXT exists for "sample.wav"
    And a transcript SRT exists for "sample.wav"

  @requires_models
  Scenario: Transcribe single file directly
    Given an audio file "interview.wav"
    When I transcribe the single file with default settings
    Then the transcript object records a real ASR result
    And the transcript file name is "interview.wav"

  @requires_models
  Scenario: Skip existing transcripts when configured
    Given a project with a mono WAV file named "existing.wav"
    And the file "existing.wav" has already been transcribed
    When I transcribe the project with skip_existing_json enabled
    Then the transcript JSON for "existing.wav" is unchanged

  @requires_models
  Scenario: Transcribe handles multiple files
    Given a project with audio files:
      | filename    |
      | audio1.wav  |
      | audio2.wav  |
      | audio3.wav  |
    When I transcribe the project with default settings
    Then transcript JSONs exist for all files
    And each transcript records a real ASR result

  # v1.1 Speaker diarization scenarios
  @requires_models
  Scenario: Transcripts have nullable speaker fields by default
    Given a project with a mono WAV file named "conversation.wav"
    When I transcribe the project with default settings
    Then a transcript JSON exists for "conversation.wav"
    And all segments have a "speaker" field
    And all segment "speaker" values are null (diarization disabled)

  @requires_models
  Scenario: Schema v2 supports speakers and turns arrays
    Given a project with a mono WAV file named "meeting.wav"
    When I transcribe the project with default settings
    Then the transcript JSON has schema version 2
    And the transcript may contain a "speakers" array
    And the transcript may contain a "turns" array
    And if "speakers" array exists, each speaker has required fields

  @requires_diarization @requires_models
  Scenario: A simulated diarizer does not invent speakers on silence
    Given a project with a mono WAV file named "test.wav"
    And the simulated diarizer is selected
    When I transcribe the project with diarization enabled
    Then the transcription completes successfully
    And the transcript records a real ASR result
    And the transcript JSON has meta.diarization.status "ok"
    And meta.diarization.backend is "stub"
    And meta.diarization.requested is true
    And the transcript has no segments, speakers or turns

  @requires_diarization @requires_models
  Scenario: Simulated turns cite only their own speech
    Given a project with the generated meeting recording
    And the simulated diarizer is selected
    When I transcribe the project with diarization enabled (min=2, max=2)
    Then the transcript JSON has meta.diarization.status "ok"
    And the transcript records a real ASR result
    And meta.diarization.backend is "stub"
    And meta.diarization.requested is true
    And meta.diarization.num_speakers equals 2
    And the "speakers" array has exactly 2 speakers
    And the "turns" array contains turn structure
    And the "turns" array has at least 2 turns
    And speaker turns alternate between the two detected speakers

  @requires_models
  Scenario: Diarization gracefully handles missing dependencies
    Given a project with a mono WAV file named "test.wav"
    And pyannote.audio is not installed
    When I transcribe the project with diarization enabled
    Then the transcription completes successfully
    And the transcript JSON has meta.diarization.status "skipped"
    And meta.diarization.requested is true
    And meta.diarization.error_type is "missing_dependency"
    And the "speakers" field is null
    And the "turns" field is null

  @requires_models
  Scenario: Diarization gracefully handles missing HF token
    Given a project with a mono WAV file named "test.wav"
    And the HF_TOKEN environment variable is not set
    When I transcribe the project with diarization enabled
    Then the transcription completes successfully
    And the transcript JSON has meta.diarization.status "skipped"
    And meta.diarization.requested is true
    And meta.diarization.error_type is "auth"
    And the "speakers" field is null
    And the "turns" field is null

  # Edge case scenarios for empty/invalid audio files (Issue #53)
  Scenario: Empty audio file produces graceful error
    Given a project with an empty audio file named "empty.wav"
    When I attempt to transcribe the project with default settings
    Then transcription fails gracefully with an error about the empty file
    And no transcript JSON is created for "empty.wav"

  @requires_models
  Scenario: Zero-duration audio file handling
    Given a project with a zero-duration WAV file named "zero_duration.wav"
    When I attempt to transcribe the project with default settings
    Then the transcription completes or fails gracefully
    And if a transcript exists for "zero_duration.wav", it records a real ASR result

  @requires_models
  Scenario: Silent audio file produces empty transcript
    Given a project with a silent audio file named "silence.wav"
    When I transcribe the project with default settings
    Then a transcript JSON exists for "silence.wav"
    And the transcript may contain zero or more segments
    And the JSON file has schema version 2

  @requires_models
  Scenario: Very short audio file is handled
    Given a project with a very short audio file named "short.wav" of 0.1 seconds
    When I transcribe the project with default settings
    Then the transcription completes or fails gracefully
    And if transcript exists, it has valid schema
