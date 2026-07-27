import pandas as pd

from harmonize.gui import (
    HarmonizeGUI,
    configuration_filepath,
    dataset_listing,
    dataset_files_in,
    display_sampling_measure,
    event_sampling_measure,
    export_filename,
    first_timestamp_for_variable,
    extracted_variables,
    frequency_summary,
    infer_source,
    infer_subject_session,
    is_enabled,
    sample_frequency,
    session_alignment_groups,
    time_scale_choices,
    variable_frequencies,
)


def test_enabled_values():
    assert is_enabled("true")
    assert is_enabled("✓")
    assert not is_enabled("false")


def test_frequency_from_datetime_index():
    frame = pd.DataFrame(
        {"gaze_x": [1.0, 2.0, 3.0]},
        index=pd.date_range("2026-01-01", periods=3, freq="20ms", name="timestamp"),
    )

    assert sample_frequency(frame, "gaze_x") == "50.0 Hz"


def test_session_frequency_without_time_axis():
    frame = pd.DataFrame({"airport": ["KAAC"]})

    assert variable_frequencies(frame) == [("airport", "session")]


def test_source_is_inferred_from_data_folder():
    assert infer_source("/project/data/UFA_Data/session.json") == "ufa"
    assert infer_source("/project/data/Varjo Data/gaze.csv") == "varjo"
    assert infer_source("/project/data/ANT-Data/physiology.csv") == "ant"


def test_subject_and_session_are_inferred_from_bids_path():
    assert infer_subject_session(
        "/project/data/sub-007/ses-02/ufa/recording.json"
    ) == ("007", "02")


def test_date_is_a_provisional_session_when_bids_entities_are_missing():
    assert infer_subject_session(
        "/project/data/UFA_Data/2026-07-23_150320-KAAC.json"
    ) == ("unknown", "20260723")


def test_temporal_alignment_groups_do_not_cross_sessions():
    entities = {
        ("ufa", "ufa-1.json"): ("007", "01"),
        ("varjo", "gaze-1.csv"): ("007", "01"),
        ("ufa", "ufa-2.json"): ("007", "02"),
    }

    assert session_alignment_groups(entities) == {
        ("007", "01"): [("ufa", "ufa-1.json"), ("varjo", "gaze-1.csv")],
        ("007", "02"): [("ufa", "ufa-2.json")],
    }


def test_legacy_configuration_gets_subject_and_session_columns():
    app = object.__new__(HarmonizeGUI)
    app.columns = ["enabled", "source", "filepath"]
    app.rows = [
        ["true", "ufa", "data/UFA_Data/2026-07-23_150320-KAAC.json"]
    ]

    app._ensure_entity_columns()

    assert app.columns == ["enabled", "subject", "session", "source", "filepath"]
    assert app.rows[0][1:3] == ["unknown", "20260723"]


def test_project_dataset_paths_are_relative(tmp_path):
    # Files outside the project remain absolute.
    dataset = tmp_path / "UFA_Data" / "session.json"
    assert configuration_filepath(dataset) == str(dataset.resolve())


def test_extracted_variables_keep_artifact_context():
    artifacts = {
        "frames": pd.DataFrame({"time": [0.0, 0.5], "speed": [10.0, 11.0]}),
        "constants": pd.Series({"airport": "KAAC"}),
    }

    assert extracted_variables(artifacts) == [
        ("frames / time", "2.00 Hz"),
        ("frames / speed", "2.00 Hz"),
        ("constants / airport", "session"),
    ]


def test_frequency_summary():
    assert frequency_summary({"60.0 Hz"}) == "60.0 Hz"
    assert frequency_summary({"60.0 Hz", "30.0 Hz"}) == "varies"


def test_sampling_display_modes():
    assert display_sampling_measure("20.0 Hz", "frequency") == "20.0 Hz"
    assert display_sampling_measure("20.0 Hz", "period") == "50.00 ms"
    assert display_sampling_measure("20.0 Hz", "combined") == "20.0 Hz"
    assert display_sampling_measure("1.00 Hz", "combined") == "1.00 s"
    assert display_sampling_measure("0.50 Hz", "combined") == "2.00 s"
    assert display_sampling_measure("session", "period") == "session"


def test_event_sampling_measure_uses_an_approximate_period():
    assert event_sampling_measure("0.033 Hz") == "events (~30.3s)"
    assert event_sampling_measure("0.03 Hz", interval=30) == "events (~30s)"
    assert event_sampling_measure("session") == "events"


def test_event_artifacts_are_marked_as_discrete_events():
    events = {"events": pd.DataFrame({"time": [0.0, 30.0], "kind": ["a", "b"]})}

    assert extracted_variables(events) == [
        ("events / time", "events (~30s)"),
        ("events / kind", "events (~30s)"),
    ]


def test_dataset_listing_includes_unloaded_configuration_files():
    listing = dataset_listing(
        ["data/UFA_Data/second.json", "data/UFA_Data/first.json"],
        {"data/UFA_Data/first.json": "20.0 Hz"},
    )

    assert listing == [
        ("data/UFA_Data/second.json", None),
        ("data/UFA_Data/first.json", "20.0 Hz"),
    ]


def test_dataset_folder_scan_is_recursive_and_filters_file_types(tmp_path):
    nested = tmp_path / "nested"
    nested.mkdir()
    for filename in ("session.json", "gaze.csv", "recording.xdf", "notes.txt"):
        (nested / filename).touch()

    assert [path.name for path in dataset_files_in(tmp_path)] == [
        "gaze.csv",
        "recording.xdf",
        "session.json",
    ]


def test_export_filename_is_unique_and_filesystem_safe():
    assert export_filename("UFA", "data/UFA Data/session 1.json", "frames / speed") == (
        "UFA__session_1__frames_speed.csv"
    )


def test_time_scale_choices_stop_at_artifact_level():
    artifacts = {
        ("ufa", "data/UFA.json"): {
            "frames": pd.DataFrame({"time": [0.0, 0.5], "speed": [1, 2]}),
            "constants": pd.Series({"airport": "KAAC"}),
        },
        ("ufa", "data/UFA-other.json"): {
            "frames": pd.DataFrame({"time": [0.0, 1.0], "speed": [1, 2]}),
        },
    }

    assert time_scale_choices(artifacts) == ["ufa/frames"]


def test_first_timestamp_is_reported_for_a_variable():
    artifacts = {
        ("ufa", "data/UFA.json"): {
            "frames": pd.DataFrame(
                {"time": [1_647_597_600, 1_647_597_601], "speed": [1, 2]}
            )
        }
    }

    assert first_timestamp_for_variable(artifacts, "ufa", "frames / speed") == (
        "2022-03-18 10:00:00"
    )
