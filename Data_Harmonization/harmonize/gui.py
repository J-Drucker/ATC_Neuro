"""Desktop configuration editor and artifact browser for Harmonize."""

from __future__ import annotations

import csv
import re
import sys
import tkinter as tk
from pathlib import Path
from tkinter import font as tkfont
from tkinter import filedialog, messagebox, ttk
from typing import Any

import numpy as np
import pandas as pd

if __package__:
    from . import load_ufa, load_varjo
else:
    # Support `python harmonize/gui.py` in addition to `python -m harmonize.gui`.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from harmonize import load_ufa, load_varjo


PROJECT_DIR = Path(__file__).resolve().parent.parent
CONFIGS_DIR = PROJECT_DIR / "configs"
DEFAULT_COLUMNS = ("enabled", "subject", "session", "source", "filepath")
ACTION_COLUMN = "__load__"
TRUE_VALUES = {"1", "true", "yes", "on", "enabled", "✓", "✔"}
LOADERS = {
    "ufa": load_ufa,
    "varjo": load_varjo,
}
DATASET_SUFFIXES = {".csv", ".json", ".xdf"}


def is_enabled(value: object) -> bool:
    """Return whether a CSV value represents an enabled row."""
    return str(value).strip().lower() in TRUE_VALUES


def format_frequency(hz: float | None) -> str:
    """Format a frequency for display."""
    if hz is None or not np.isfinite(hz) or hz <= 0:
        return "session"
    if hz >= 100:
        return f"{hz:,.0f} Hz"
    if hz >= 10:
        return f"{hz:,.1f} Hz"
    return f"{hz:,.2f} Hz"


def _time_values(data: pd.DataFrame | pd.Series) -> pd.Series | None:
    """Find the most likely time axis in an artifact."""
    index = data.index
    if isinstance(index, pd.MultiIndex):
        for name in ("timestamp", "time"):
            if name in index.names:
                return pd.Series(index.get_level_values(name), index=index)
    elif index.name in {"timestamp", "time"}:
        return pd.Series(index, index=index)

    if isinstance(data, pd.DataFrame):
        for column in data.columns:
            name = column[-1] if isinstance(column, tuple) else column
            if str(name).lower() in {"timestamp", "time"}:
                return pd.Series(data[column].to_numpy(), index=data.index)
    return None


def sample_interval_seconds(
    data: pd.DataFrame | pd.Series,
    variable: object | None = None,
) -> float | None:
    """Estimate a variable's median interval in seconds from its time values."""
    times = _time_values(data)
    if times is None:
        return None

    if variable is not None and isinstance(data, pd.DataFrame):
        times = times[data[variable].notna()]

    times = times.dropna()
    if len(times) < 2:
        return None

    if pd.api.types.is_datetime64_any_dtype(times.dtype):
        seconds = (
            times.astype("datetime64[ns]").astype("int64").to_numpy(dtype=float)
            / 1_000_000_000
        )
    else:
        numeric = pd.to_numeric(times, errors="coerce").dropna()
        if len(numeric) < 2:
            parsed = pd.to_datetime(times, errors="coerce").dropna()
            if len(parsed) < 2:
                return None
            seconds = (
                parsed.astype("datetime64[ns]").astype("int64").to_numpy(dtype=float)
                / 1_000_000_000
            )
        else:
            seconds = numeric.to_numpy(dtype=float)

    differences = np.diff(np.unique(seconds))
    differences = differences[differences > 0]
    if not len(differences):
        return None
    return float(np.median(differences))


def sample_frequency(
    data: pd.DataFrame | pd.Series,
    variable: object | None = None,
) -> str:
    """Estimate a variable's sampling frequency from its non-null time values."""
    interval = sample_interval_seconds(data, variable)
    return "session" if interval is None else format_frequency(1.0 / interval)


def variable_frequencies(artifact: Any) -> list[tuple[str, str]]:
    """Return display names and frequencies for an artifact's variables."""
    if isinstance(artifact, pd.DataFrame):
        return [
            (_variable_name(column), sample_frequency(artifact, column))
            for column in artifact.columns
        ]
    if isinstance(artifact, pd.Series):
        # Series produced for constants contain one session-level variable per row.
        return [(str(name), "session") for name in artifact.index]
    return [("value", "session")]


def extracted_variables(artifacts: dict[str, Any]) -> list[tuple[str, str]]:
    """Name each extracted variable uniquely within a source."""
    variables: list[tuple[str, str]] = []
    for artifact_name, artifact in artifacts.items():
        for variable, frequency in variable_frequencies(artifact):
            if str(artifact_name).lower().startswith("event"):
                frequency = event_sampling_measure(
                    frequency,
                    interval=sample_interval_seconds(artifact, variable),
                )
            variables.append((f"{artifact_name} / {variable}", frequency))
    return variables


def frequency_summary(frequencies: set[str]) -> str:
    """Summarize a variable's frequency across successfully loaded files."""
    if len(frequencies) == 1:
        return next(iter(frequencies))
    return "varies"


def sample_period(frequency: str) -> str:
    """Express a frequency string as a human-scaled sample period."""
    if not frequency.endswith(" Hz"):
        return frequency
    try:
        hertz = float(frequency.removesuffix(" Hz").replace(",", ""))
    except ValueError:
        return frequency
    if hertz <= 0:
        return "session"

    seconds = 1 / hertz
    if seconds >= 1:
        return f"{seconds:.2f} s"
    if seconds >= 1e-3:
        return f"{seconds * 1e3:.2f} ms"
    if seconds >= 1e-6:
        return f"{seconds * 1e6:.2f} µs"
    return f"{seconds * 1e9:.2f} ns"


def event_sampling_measure(frequency: str, interval: float | None = None) -> str:
    """Describe discrete events by their approximate inter-event interval."""
    if interval is not None:
        if interval >= 1:
            period = f"{interval:g} s"
        elif interval >= 1e-3:
            period = f"{interval * 1e3:g} ms"
        elif interval >= 1e-6:
            period = f"{interval * 1e6:g} µs"
        else:
            period = f"{interval * 1e9:g} ns"
    else:
        period = sample_period(frequency)
    if period == "session":
        return "events"
    try:
        value, unit = period.split(maxsplit=1)
        return f"events (~{float(value):g}{unit})"
    except (ValueError, TypeError):
        return "events"


def display_sampling_measure(frequency: str, mode: str) -> str:
    """Select a frequency or period representation for the viewer."""
    if mode == "frequency" or not frequency.endswith(" Hz"):
        return frequency
    if mode == "period":
        return sample_period(frequency)

    try:
        hertz = float(frequency.removesuffix(" Hz").replace(",", ""))
    except ValueError:
        return frequency
    # In combined mode, use the representation whose base-unit value is > 1.
    # At exactly 1 Hz, period is more informative than a tie.
    return frequency if hertz > 1 else sample_period(frequency)


def dataset_listing(
    configured_files: list[str], extracted_files: dict[str, str]
) -> list[tuple[str, str | None]]:
    """List every configured dataset and any successfully loaded extras."""
    filenames: list[str] = []
    for filename in configured_files:
        if filename not in filenames:
            filenames.append(filename)
    filenames.extend(sorted(set(extracted_files) - set(filenames)))
    return [(filename, extracted_files.get(filename)) for filename in filenames]


def _variable_name(variable: object) -> str:
    if isinstance(variable, tuple):
        return " / ".join(str(part) for part in variable if str(part))
    return str(variable)


def infer_source(path: str | Path) -> str:
    """Infer a source name from a dataset's containing directory."""
    path = Path(path)
    for parent in path.parents:
        name = parent.name.strip().lower()
        normalized = name.replace("-", "_").replace(" ", "_")
        if normalized.endswith("_data") and len(normalized) > len("_data"):
            return normalized.removesuffix("_data")
        if normalized in LOADERS:
            return normalized

    fallback = path.parent.name.strip().lower()
    return fallback.replace("-", "_").replace(" ", "_")


def infer_subject_session(path: str | Path) -> tuple[str, str]:
    """Infer BIDS-compatible subject and session labels from a dataset path."""
    path = Path(path)
    searchable_parts = [*path.parts, path.stem]

    def match_entity(patterns: tuple[str, ...]) -> str:
        for part in reversed(searchable_parts):
            for pattern in patterns:
                match = re.search(pattern, part, flags=re.IGNORECASE)
                if match:
                    return re.sub(r"[^A-Za-z0-9]+", "", match.group(1))
        return ""

    subject = match_entity(
        (
            r"(?:^|[_\-. ])sub-([A-Za-z0-9]+)",
            r"(?:^|[_\-. ])subject[_\-. ]*([A-Za-z0-9]+)",
            r"(?:^|[_\-. ])participant[_\-. ]*([A-Za-z0-9]+)",
        )
    )
    session = match_entity(
        (
            r"(?:^|[_\-. ])ses-([A-Za-z0-9]+)",
            r"(?:^|[_\-. ])session[_\-. ]*([A-Za-z0-9]+)",
        )
    )
    if not session:
        for part in reversed(searchable_parts):
            date = re.search(r"((?:19|20)\d{2})[-_]?(\d{2})[-_]?(\d{2})", part)
            if date:
                session = "".join(date.groups())
                break

    # These are conspicuous placeholders, not claims about the source data.
    return subject or "unknown", session or "unknown"


def session_alignment_groups(
    dataset_entities: dict[tuple[str, str], tuple[str, str]],
) -> dict[tuple[str, str], list[tuple[str, str]]]:
    """Group loaded source files by the subject/session alignment boundary."""
    groups: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for dataset, entities in dataset_entities.items():
        groups.setdefault(entities, []).append(dataset)
    return groups


def configuration_filepath(path: str | Path) -> str:
    """Use a portable project-relative path when the dataset is in the project."""
    path = Path(path).expanduser().resolve()
    try:
        return str(path.relative_to(PROJECT_DIR))
    except ValueError:
        return str(path)


def dataset_files_in(folder: str | Path) -> list[Path]:
    """Return supported dataset files in a folder and all of its subfolders."""
    folder = Path(folder)
    return sorted(
        path
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() in DATASET_SUFFIXES
    )


def export_filename(source: str, filepath: str, artifact_name: str) -> str:
    """Create a stable, filesystem-safe CSV filename for an exported artifact."""
    stem = Path(filepath).stem
    parts = (source, stem, artifact_name)
    safe_parts = [re.sub(r"[^A-Za-z0-9_.-]+", "_", str(part)) for part in parts]
    return "__".join(safe_parts) + ".csv"


def time_scale_choices(
    loaded_artifacts: dict[tuple[str, str], dict[str, Any]]
) -> list[str]:
    """Return unique source/artifact choices that have a usable time axis."""
    choices: set[str] = set()
    for (source, _filepath), artifacts in loaded_artifacts.items():
        for artifact_name, artifact in artifacts.items():
            if any(
                frequency != "session"
                for _variable, frequency in variable_frequencies(artifact)
            ):
                choices.add(f"{source}/{artifact_name}")
    return sorted(choices)


def first_timestamp_for_variable(
    loaded_artifacts: dict[tuple[str, str], dict[str, Any]],
    source: str,
    variable_name: str,
) -> str:
    """Find the earliest timestamp available for a source/artifact variable."""
    if " / " not in variable_name:
        return "—"
    artifact_name, display_name = variable_name.split(" / ", maxsplit=1)
    candidates: list[tuple[float, str]] = []
    for (artifact_source, _filepath), artifacts in loaded_artifacts.items():
        if artifact_source != source or artifact_name not in artifacts:
            continue
        artifact = artifacts[artifact_name]
        if not isinstance(artifact, pd.DataFrame):
            continue
        matching_columns = [
            column for column in artifact.columns if _variable_name(column) == display_name
        ]
        for column in matching_columns:
            times = _time_values(artifact)
            if times is None:
                continue
            times = times[artifact[column].notna()].dropna()
            if not len(times):
                continue
            # Data may not be sorted by time; report the earliest timestamp.
            value = times.min()
            if pd.api.types.is_datetime64_any_dtype(times.dtype):
                timestamp = pd.Timestamp(value)
                candidates.append((timestamp.timestamp(), timestamp.isoformat(sep=" ", timespec="milliseconds")))
            else:
                numeric = pd.to_numeric(pd.Series(times), errors="coerce").dropna()
                if not len(numeric):
                    continue
                first = float(numeric.iloc[0])
                if first > 100_000_000:
                    timestamp = pd.to_datetime(first, unit="s")
                    candidates.append((first, timestamp.isoformat(sep=" ", timespec="seconds")))
                else:
                    candidates.append((first, f"{first:g}"))
    return min(candidates)[1] if candidates else "—"


class LoadButton(tk.Canvas):
    """A small rounded, high-contrast button for use inside a table row."""

    def __init__(
        self,
        master: tk.Misc,
        command: Any,
        *,
        enabled: bool,
        background: str,
    ) -> None:
        super().__init__(
            master,
            height=22,
            highlightthickness=0,
            borderwidth=0,
            background=background,
            takefocus=False,
        )
        self._command = command
        self._enabled = enabled
        self._hovered = False
        self.bind("<Configure>", lambda _event: self._draw())
        self.bind("<Enter>", self._enter)
        self.bind("<Leave>", self._leave)
        self.bind("<ButtonRelease-1>", self._click)
        self._draw()

    def _enter(self, _event: tk.Event) -> None:
        if self._enabled:
            self._hovered = True
            self._draw()

    def _leave(self, _event: tk.Event) -> None:
        self._hovered = False
        self._draw()

    def _click(self, _event: tk.Event) -> None:
        if self._enabled:
            self._command()

    def _draw_pill(self, x1: int, y1: int, x2: int, y2: int, color: str) -> None:
        radius = max((y2 - y1) // 2, 1)
        self.create_rectangle(x1 + radius, y1, x2 - radius, y2, fill=color, outline="")
        self.create_oval(x1, y1, x1 + 2 * radius, y2, fill=color, outline="")
        self.create_oval(x2 - 2 * radius, y1, x2, y2, fill=color, outline="")

    def _draw(self) -> None:
        self.delete("all")
        width = max(self.winfo_width(), 1)
        height = max(self.winfo_height(), 1)
        if self._enabled:
            fill = "#1d4ed8" if self._hovered else "#2563eb"
            text_color = "#ffffff"
            shine = "#60a5fa"
        else:
            fill = "#e5e7eb"
            text_color = "#9ca3af"
            shine = "#f3f4f6"

        self._draw_pill(1, 1, width - 1, height - 1, fill)
        # A short, translucent-looking highlight gives the button a gentle gloss.
        self.create_line(10, 4, width - 10, 4, fill=shine, width=2, capstyle=tk.ROUND)
        self.create_text(
            width // 2,
            height // 2 + 1,
            text="Load",
            fill=text_color,
            font=("Helvetica Neue", 10, "bold"),
        )


class HarmonizeWindow(tk.Toplevel):
    """Configure a future harmonization run from data already loaded in the app."""

    def __init__(self, app: "HarmonizeGUI") -> None:
        super().__init__(app)
        self.app = app
        self.title("Harmonize")
        self.geometry("1280x680")
        self.minsize(900, 460)
        self.selected_variables: set[tuple[str, str]] = set()
        self._file_sort_column: str | None = None
        self._file_sort_reverse = False
        self._variable_sort_column: str | None = None
        self._variable_sort_reverse = False

        panes = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        panes.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        self._build_files_pane(panes)
        self._build_variables_pane(panes)
        self._build_options_pane(panes)
        self.protocol("WM_DELETE_WINDOW", self.close)

    def close(self) -> None:
        """Release this secondary window without affecting the main app."""
        try:
            self.grab_release()
        except tk.TclError:
            pass
        self.destroy()

    def _build_files_pane(self, panes: ttk.Panedwindow) -> None:
        frame = ttk.Frame(panes, padding=8)
        panes.add(frame, weight=3)
        ttk.Label(frame, text="Loaded files", font=("Helvetica", 13, "bold")).pack(
            anchor=tk.W, pady=(0, 8)
        )

        tree_frame = ttk.Frame(frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        self.files_tree = ttk.Treeview(
            tree_frame,
            columns=("subject", "session", "source", "filepath"),
            show="headings",
            selectmode="browse",
        )
        self.files_tree.column("subject", width=90, minwidth=75, stretch=False)
        self.files_tree.column("session", width=105, minwidth=85, stretch=False)
        self.files_tree.column("source", width=95, minwidth=80, stretch=False)
        self.files_tree.column("filepath", width=270, minwidth=180, stretch=True)
        scrollbar = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.files_tree.yview
        )
        self.files_tree.configure(yscrollcommand=scrollbar.set)
        self.files_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self._render_files()

    def _render_files(self) -> None:
        columns = ("subject", "session", "source", "filepath")
        labels = {
            "subject": "Subject",
            "session": "Session",
            "source": "Source",
            "filepath": "File",
        }
        for column in columns:
            label = labels[column]
            if column == self._file_sort_column:
                label += " ▼" if self._file_sort_reverse else " ▲"
            self.files_tree.heading(
                column,
                text=label,
                command=lambda sort_column=column: self._sort_files(sort_column),
            )

        rows = self.app.loaded_file_rows()
        if self._file_sort_column is not None:
            column_index = columns.index(self._file_sort_column)
            rows.sort(
                key=lambda row: row[column_index].casefold(),
                reverse=self._file_sort_reverse,
            )
        self.files_tree.delete(*self.files_tree.get_children())
        for row in rows:
            self.files_tree.insert("", tk.END, values=row)

    def _sort_files(self, column: str) -> None:
        if column == self._file_sort_column:
            self._file_sort_reverse = not self._file_sort_reverse
        else:
            self._file_sort_column = column
            self._file_sort_reverse = False
        self._render_files()

    def _build_variables_pane(self, panes: ttk.Panedwindow) -> None:
        frame = ttk.Frame(panes, padding=8)
        panes.add(frame, weight=3)
        ttk.Label(
            frame,
            text="Variables to include",
            font=("Helvetica", 13, "bold"),
        ).pack(anchor=tk.W, pady=(0, 8))
        ttk.Label(
            frame,
            text="Click a checkmark to include or exclude a variable.",
        ).pack(anchor=tk.W, pady=(0, 8))

        tree_frame = ttk.Frame(frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        self.variable_tree = ttk.Treeview(
            tree_frame,
            columns=("variable", "sampling", "first_timestamp"),
            show="tree headings",
        )
        self.variable_tree.column("#0", width=65, minwidth=65, anchor=tk.CENTER, stretch=False)
        self.variable_tree.column("variable", width=245, minwidth=170)
        self.variable_tree.column("sampling", width=115, minwidth=100, anchor=tk.E)
        self.variable_tree.column("first_timestamp", width=185, minwidth=150, anchor=tk.E)
        scrollbar = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.variable_tree.yview
        )
        self.variable_tree.configure(yscrollcommand=scrollbar.set)
        self.variable_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        self.selected_variables.update(
            (source, variable)
            for source, variables in self.app.extracted.items()
            for variable in variables
        )
        self._render_variables()
        self.variable_tree.bind("<Button-1>", self._toggle_variable)

    def _render_variables(self) -> None:
        labels = {
            "#0": "Include",
            "variable": "Source / variable",
            "sampling": "Sampling",
            "first_timestamp": "First timestamp",
        }
        for column, label in labels.items():
            if column == self._variable_sort_column:
                label += " ▼" if self._variable_sort_reverse else " ▲"
            self.variable_tree.heading(
                column,
                text=label,
                command=lambda sort_column=column: self._sort_variables(sort_column),
            )

        self.variable_tree.delete(*self.variable_tree.get_children())
        source_rows = sorted(
            self.app.extracted.items(),
            reverse=(
                self._variable_sort_column == "variable"
                and self._variable_sort_reverse
            ),
        )
        for source, variables in source_rows:
            source_item = self.variable_tree.insert(
                "", tk.END, text="", values=(source, "", ""), open=True
            )
            variable_rows = []
            for variable, files in variables.items():
                key = (source, variable)
                sampling = self.app._display_sampling(
                    frequency_summary(set(files.values()))
                )
                first_timestamp = first_timestamp_for_variable(
                    self.app.loaded_artifacts, source, variable
                )
                variable_rows.append((variable, files, sampling, first_timestamp))

            if self._variable_sort_column is not None:
                column = self._variable_sort_column
                if column == "#0":
                    sort_key = lambda row: (source, row[0]) in self.selected_variables
                elif column == "variable":
                    sort_key = lambda row: row[0].casefold()
                elif column == "sampling":
                    sort_key = lambda row: row[2].casefold()
                else:
                    sort_key = lambda row: row[3]
                variable_rows.sort(key=sort_key, reverse=self._variable_sort_reverse)
            else:
                variable_rows.sort(key=lambda row: row[0].casefold())

            for variable, _files, sampling, first_timestamp in variable_rows:
                key = (source, variable)
                self.variable_tree.insert(
                    source_item,
                    tk.END,
                    text="✓" if key in self.selected_variables else "☐",
                    values=(
                        variable,
                        sampling,
                        first_timestamp,
                    ),
                    tags=(f"{source}\x1f{variable}",),
                )

    def _sort_variables(self, column: str) -> None:
        if column == self._variable_sort_column:
            self._variable_sort_reverse = not self._variable_sort_reverse
        else:
            self._variable_sort_column = column
            self._variable_sort_reverse = False
        self._render_variables()

    def _build_options_pane(self, panes: ttk.Panedwindow) -> None:
        frame = ttk.Frame(panes, padding=12)
        panes.add(frame, weight=2)
        ttk.Label(frame, text="Harmonization options", font=("Helvetica", 13, "bold")).pack(
            anchor=tk.W, pady=(0, 16)
        )

        ttk.Label(frame, text="Which time scale?").pack(anchor=tk.W)
        time_scale_options = ["Automatic"]
        time_scale_options.extend(time_scale_choices(self.app.loaded_artifacts))
        self.time_scale = tk.StringVar(value=time_scale_options[0])
        ttk.Combobox(
            frame,
            textvariable=self.time_scale,
            values=time_scale_options,
            state="readonly",
        ).pack(fill=tk.X, pady=(4, 18))
        ttk.Label(
            frame,
            text="Use timestamps from the selected variable as the reference time scale.",
            wraplength=250,
        ).pack(anchor=tk.W, pady=(0, 10))

        ttk.Label(frame, text="Fit other variables to that time scale").pack(anchor=tk.W)
        self.fit_method = tk.StringVar(value="interpolate")
        ttk.Radiobutton(
            frame,
            text="Interpolate samples",
            value="interpolate",
            variable=self.fit_method,
        ).pack(anchor=tk.W, pady=(4, 0))
        ttk.Radiobutton(
            frame,
            text="Downsample only",
            value="downsample",
            variable=self.fit_method,
        ).pack(anchor=tk.W, pady=(2, 18))

        warning = ttk.Label(
            frame,
            text=(
                "⚠ Experimental alignment: datasets are currently linked by "
                "aligning their first timestamp only when Subject and Session "
                "match. This is "
                "probably not a good idea, but is being used to get the pipeline "
                "working."
            ),
            wraplength=270,
            justify=tk.LEFT,
            foreground="#9a3412",
        )
        warning.pack(anchor=tk.W, fill=tk.X, pady=(0, 16))

        ttk.Label(frame, text="Combine datasets?").pack(anchor=tk.W)
        self.combine_datasets = tk.StringVar(value="combined")
        combine_options = (
            ("One harmonized dataset", "combined"),
            ("One dataset per session", "per_session"),
            ("One dataset per participant", "per_participant"),
            ("One dataset per source", "per_source"),
        )
        for index, (label, value) in enumerate(combine_options):
            ttk.Radiobutton(
                frame,
                text=label,
                value=value,
                variable=self.combine_datasets,
            ).pack(anchor=tk.W, pady=(4 if index == 0 else 2, 0))

    def _toggle_variable(self, event: tk.Event) -> str | None:
        if self.variable_tree.identify_region(event.x, event.y) != "cell":
            return None
        item = self.variable_tree.identify_row(event.y)
        column = self.variable_tree.identify_column(event.x)
        if not item or column != "#0":
            return None
        tags = self.variable_tree.item(item, "tags")
        if not tags:
            return None
        source, variable = tags[0].split("\x1f", maxsplit=1)
        key = (source, variable)
        if key in self.selected_variables:
            self.selected_variables.remove(key)
        else:
            self.selected_variables.add(key)
        self._render_variables()
        return "break"

class HarmonizeGUI(tk.Tk):
    """Load configurations, run source loaders, and inspect their artifacts."""

    def __init__(self) -> None:
        super().__init__()
        self.title("Harmonize")
        self.geometry("1180x620")
        self.minsize(760, 420)

        self.config_path: Path | None = None
        self.columns: list[str] = list(DEFAULT_COLUMNS)
        self.rows: list[list[str]] = []
        # source -> variable -> configured file path -> sample frequency
        self.extracted: dict[str, dict[str, dict[str, str]]] = {}
        self.loaded_artifacts: dict[tuple[str, str], dict[str, Any]] = {}
        # (source, filepath) -> (subject, session)
        self.dataset_entities: dict[tuple[str, str], tuple[str, str]] = {}
        self._cell_editor: ttk.Entry | None = None
        self._load_buttons: dict[str, LoadButton] = {}
        self._loaded_files: set[tuple[str, str]] = set()
        self._viewer_frame: ttk.Frame | None = None
        self._sampling_mode = "frequency"
        self._sort_column: str | None = None
        self._sort_reverse = False
        self._after_ids: set[str] = set()
        self._closing = False

        CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
        self._build_menu()
        self._build_content()
        self._render_table()
        self.protocol("WM_DELETE_WINDOW", self.close)
        self.bind_all("<Command-q>", lambda _event: self.close())
        self.bind_all("<Control-q>", lambda _event: self.close())

    def _build_menu(self) -> None:
        menu_bar = tk.Menu(self)
        file_menu = tk.Menu(menu_bar, tearoff=False)
        file_menu.add_command(
            label="New Configuration…",
            command=self.new_configuration,
            accelerator="Ctrl+N",
        )
        file_menu.add_separator()
        file_menu.add_command(
            label="Load Configuration…",
            command=self.load_configuration,
            accelerator="Ctrl+O",
        )
        file_menu.add_command(
            label="Save Configuration…",
            command=self.save_configuration,
            accelerator="Ctrl+S",
        )
        menu_bar.add_cascade(label="File", menu=file_menu)

        workflow_menu = tk.Menu(menu_bar, tearoff=False)
        workflow_menu.add_command(label="Harmonize", command=self.open_harmonize_window)
        workflow_menu.add_command(label="Export…", command=self.export_datasets)
        menu_bar.add_cascade(label="Workflow", menu=workflow_menu)
        self.configure(menu=menu_bar)

        self.bind_all("<Control-n>", lambda _event: self.new_configuration())
        self.bind_all("<Control-o>", lambda _event: self.load_configuration())
        self.bind_all("<Control-s>", lambda _event: self.save_configuration())

    def _build_content(self) -> None:
        toolbar = ttk.Frame(self, padding=(10, 10, 10, 6))
        toolbar.pack(fill=tk.X)
        self._add_files_menu = tk.Menu(toolbar, tearoff=False)
        self._add_files_menu.add_command(label="Files…", command=self.add_files)
        self._add_files_menu.add_command(label="Folder…", command=self.add_folder)
        self._add_files_button = ttk.Menubutton(toolbar, text="Add data…")
        self._add_files_button.configure(menu=self._add_files_menu)
        self._add_files_button.pack(side=tk.LEFT)
        ttk.Button(toolbar, text="Remove selected", command=self.remove_selected).pack(
            side=tk.LEFT, padx=(6, 0)
        )
        self._load_all_button = ttk.Button(toolbar, text="Load all", command=self.load_all)
        self._load_all_button.pack(
            side=tk.LEFT, padx=(6, 0)
        )
        self._enable_all_button = ttk.Button(
            toolbar,
            text="Enable all",
            command=self.enable_all,
        )
        self._enable_all_button.pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(
            toolbar,
            text="Click a checkmark to toggle it; double-click other cells to edit.",
        ).pack(side=tk.RIGHT)

        self.status = tk.StringVar(value=f"Configuration directory: {CONFIGS_DIR}")
        ttk.Label(
            self,
            textvariable=self.status,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
        ).pack(fill=tk.X, side=tk.BOTTOM)

        self.panes = ttk.Panedwindow(self, orient=tk.HORIZONTAL)
        self.panes.pack(fill=tk.BOTH, expand=True)

        table_frame = ttk.Frame(self.panes, padding=(10, 0, 6, 6))
        self.panes.add(table_frame, weight=3)

        style = ttk.Style(self)
        style.configure("Config.Treeview", rowheight=30)
        self.table = ttk.Treeview(
            table_frame,
            show="headings",
            selectmode="extended",
            style="Config.Treeview",
        )
        vertical_scroll = ttk.Scrollbar(table_frame, orient=tk.VERTICAL)
        horizontal_scroll = ttk.Scrollbar(table_frame, orient=tk.HORIZONTAL)
        self.table.configure(
            yscrollcommand=vertical_scroll.set,
            xscrollcommand=horizontal_scroll.set,
        )
        vertical_scroll.configure(command=self._table_yview)
        horizontal_scroll.configure(command=self._table_xview)
        self.table.grid(row=0, column=0, sticky="nsew")
        vertical_scroll.grid(row=0, column=1, sticky="ns")
        horizontal_scroll.grid(row=1, column=0, sticky="ew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)

        self.table.bind("<Button-1>", self._handle_table_click)
        self.table.bind("<Double-1>", self._begin_cell_edit)
        self.table.bind("<Configure>", self._schedule_load_button_layout)
        self.table.bind("<MouseWheel>", self._schedule_load_button_layout)
        self.table.bind("<Button-4>", self._schedule_load_button_layout)
        self.table.bind("<Button-5>", self._schedule_load_button_layout)
        self.table.bind("<KeyRelease>", self._schedule_load_button_layout)

    def _ensure_viewer(self) -> None:
        if self._viewer_frame is not None:
            return

        self._viewer_frame = ttk.Frame(self.panes, padding=(6, 0, 10, 6))
        self.panes.add(self._viewer_frame, weight=2)
        ttk.Label(
            self._viewer_frame,
            text="Extracted variables",
            font=("TkDefaultFont", 12, "bold"),
        ).pack(anchor=tk.W, pady=(0, 6))

        tree_frame = ttk.Frame(self._viewer_frame)
        tree_frame.pack(fill=tk.BOTH, expand=True)
        style = ttk.Style(self)
        style.configure("Artifact.Treeview", font=("Helvetica", 12))
        self.artifact_tree = ttk.Treeview(
            tree_frame,
            columns=("frequency",),
            show="tree headings",
            style="Artifact.Treeview",
        )
        self.artifact_tree.heading("#0", text="Source / variable / file")
        self._update_sampling_heading()
        self.artifact_tree.column("#0", width=310, minwidth=170)
        self.artifact_tree.column("frequency", width=125, minwidth=105, anchor=tk.E)
        self._dataset_file_font = tkfont.Font(
            root=self,
            family="Helvetica",
            size=10,
        )
        self._pending_font = tkfont.Font(
            root=self,
            family="Helvetica",
            size=10,
            slant="italic",
        )
        self.artifact_tree.tag_configure("dataset_file", font=self._dataset_file_font)
        self.artifact_tree.tag_configure(
            "not_loaded", foreground="#858585", font=self._pending_font
        )
        scroll = ttk.Scrollbar(
            tree_frame, orient=tk.VERTICAL, command=self.artifact_tree.yview
        )
        self.artifact_tree.configure(yscrollcommand=scroll.set)
        self.artifact_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scroll.pack(side=tk.RIGHT, fill=tk.Y)

    def new_configuration(self) -> None:
        """Create a configuration from one or more selected dataset files."""
        filenames = self._select_dataset_files()
        if not filenames:
            return

        self.config_path = None
        self.columns = list(DEFAULT_COLUMNS)
        self.rows = [self._configuration_row(filename) for filename in filenames]
        self._sort_column = None
        self._sort_reverse = False
        self._clear_loaded_sources()
        self._render_table()
        self.status.set(f"New configuration — {len(self.rows)} dataset(s)")

    def add_files(self) -> None:
        """Append one or more selected datasets to the active configuration."""
        filenames = self._select_dataset_files()
        if not filenames:
            return
        self._add_dataset_files(filenames)

    def add_folder(self) -> None:
        """Recursively add supported datasets from a selected folder."""
        folder = filedialog.askdirectory(
            title="Add datasets from folder",
            initialdir=PROJECT_DIR / "data",
            mustexist=True,
        )
        if not folder:
            return

        filenames = dataset_files_in(folder)
        if not filenames:
            messagebox.showinfo(
                "No datasets found",
                "No CSV, JSON, or XDF files were found in this folder.",
            )
            return
        if len(filenames) > 50 and not messagebox.askyesno(
            "Add many datasets?",
            f"Found {len(filenames)} CSV, JSON, or XDF files. Add them all?",
        ):
            return
        self._add_dataset_files(tuple(str(filename) for filename in filenames))

    def _add_dataset_files(self, filenames: tuple[str, ...]) -> None:
        """Append selected paths after checking the configuration schema."""
        if "source" not in self.columns or "filepath" not in self.columns:
            messagebox.showerror(
                "Configuration needs source columns",
                'Add "source" and "filepath" columns before adding files.',
            )
            return

        self.rows.extend(self._configuration_row(filename) for filename in filenames)
        self._render_table()
        self.status.set(f"Added {len(filenames)} dataset(s)")

    def _select_dataset_files(self) -> tuple[str, ...]:
        return filedialog.askopenfilenames(
            title="Select datasets",
            initialdir=PROJECT_DIR / "data",
            filetypes=(
                ("Supported datasets", "*.json *.csv"),
                ("JSON files", "*.json"),
                ("CSV files", "*.csv"),
                ("XDF files", "*.xdf"),
                ("All files", "*"),
            ),
        )

    def _configuration_row(self, filename: str) -> list[str]:
        row = [""] * len(self.columns)
        if "enabled" in self.columns:
            row[self.columns.index("enabled")] = "true"
        subject, session = infer_subject_session(filename)
        if "subject" in self.columns:
            row[self.columns.index("subject")] = subject
        if "session" in self.columns:
            row[self.columns.index("session")] = session
        row[self.columns.index("source")] = infer_source(filename)
        row[self.columns.index("filepath")] = configuration_filepath(filename)
        return row

    def _ensure_entity_columns(self) -> None:
        """Upgrade older configurations with editable subject/session columns."""
        if "subject" in self.columns and "session" in self.columns:
            return

        old_columns = list(self.columns)
        row_dicts = [dict(zip(old_columns, row)) for row in self.rows]
        remaining = [
            column for column in old_columns if column not in {"subject", "session"}
        ]
        insertion_index = 1 if remaining and remaining[0] == "enabled" else 0
        self.columns = [
            *remaining[:insertion_index],
            "subject",
            "session",
            *remaining[insertion_index:],
        ]

        upgraded_rows: list[list[str]] = []
        for row in row_dicts:
            subject, session = infer_subject_session(row.get("filepath", ""))
            subject = row.get("subject") or row.get("participant") or subject
            session = row.get("session") or session
            upgraded = {
                **row,
                "subject": subject,
                "session": session,
            }
            upgraded_rows.append([upgraded.get(column, "") for column in self.columns])
        self.rows = upgraded_rows

    def load_configuration(self) -> None:
        filename = filedialog.askopenfilename(
            title="Load configuration",
            initialdir=CONFIGS_DIR,
            filetypes=(("CSV configuration", "*.csv"),),
        )
        if not filename:
            return

        path = Path(filename)
        try:
            with path.open("r", newline="", encoding="utf-8-sig") as config_file:
                contents = list(csv.reader(config_file))
        except (OSError, UnicodeError, csv.Error) as error:
            messagebox.showerror("Unable to load configuration", str(error))
            return

        if not contents or not contents[0]:
            messagebox.showerror("Invalid configuration", "The CSV needs a header row.")
            return
        if len(set(contents[0])) != len(contents[0]):
            messagebox.showerror(
                "Invalid configuration", "Every CSV column needs a unique name."
            )
            return

        self.columns = contents[0]
        width = len(self.columns)
        self.rows = [(row + [""] * width)[:width] for row in contents[1:]]
        self._ensure_entity_columns()
        self.config_path = path
        self._sort_column = None
        self._sort_reverse = False
        self._clear_loaded_sources()
        self._render_table()
        self.status.set(f"Loaded {path.name} — {len(self.rows)} row(s)")

    def open_harmonize_window(self) -> None:
        """Open the reserved workspace for future harmonization controls."""
        if not self.loaded_artifacts:
            messagebox.showinfo(
                "Nothing to harmonize",
                "Load one or more source files before opening the harmonization workspace.",
            )
            return
        HarmonizeWindow(self)

    def export_datasets(self) -> None:
        """Export all successfully loaded artifacts as CSV datasets."""
        if not self.loaded_artifacts:
            messagebox.showinfo(
                "Nothing to export",
                "Load one or more source files before exporting datasets.",
            )
            return
        output_directory = filedialog.askdirectory(
            title="Choose export folder",
            initialdir=PROJECT_DIR,
            mustexist=True,
        )
        if not output_directory:
            return

        destination = Path(output_directory)
        exported = 0
        failures: list[str] = []
        for (source, filepath), artifacts in self.loaded_artifacts.items():
            for artifact_name, artifact in artifacts.items():
                if not isinstance(artifact, (pd.DataFrame, pd.Series)):
                    failures.append(f"{source} / {artifact_name} (unsupported type)")
                    continue
                output_path = destination / export_filename(source, filepath, artifact_name)
                try:
                    artifact.to_csv(output_path)
                    exported += 1
                except (OSError, ValueError) as error:
                    failures.append(f"{output_path.name} ({error})")

        if failures:
            messagebox.showwarning(
                "Some datasets were not exported",
                "\n".join(failures),
            )
        self.status.set(f"Exported {exported} dataset(s) to {destination}")

    def save_configuration(self) -> None:
        initial_name = self.config_path.name if self.config_path else "configuration.csv"
        filename = filedialog.asksaveasfilename(
            title="Save configuration",
            initialdir=CONFIGS_DIR,
            initialfile=initial_name,
            defaultextension=".csv",
            filetypes=(("CSV configuration", "*.csv"),),
        )
        if not filename:
            return

        path = Path(filename)
        try:
            with path.open("w", newline="", encoding="utf-8") as config_file:
                writer = csv.writer(config_file)
                writer.writerow(self.columns)
                writer.writerows(self.rows)
        except OSError as error:
            messagebox.showerror("Unable to save configuration", str(error))
            return

        self.config_path = path
        self.status.set(f"Saved {path.name} — {len(self.rows)} row(s)")

    def load_all(self) -> None:
        """Load every enabled source file from the active configuration."""
        if not self.rows:
            self.status.set("No configuration rows to load")
            return

        enabled_index = self.columns.index("enabled") if "enabled" in self.columns else None
        rows_to_load = [
            index
            for index, row in enumerate(self.rows)
            if enabled_index is None or is_enabled(row[enabled_index])
        ]
        if not rows_to_load:
            self.status.set("No enabled configuration rows to load")
            return

        failures = [
            self.rows[index]
            for index in rows_to_load
            if not self._load_row(index, show_errors=False)
        ]
        if failures:
            filenames = ", ".join(
                row[self.columns.index("filepath")]
                if "filepath" in self.columns
                else "unknown file"
                for row in failures
            )
            messagebox.showerror("Some files could not be loaded", filenames)
        else:
            self.status.set(f"Loaded {len(rows_to_load)} configured file(s)")

    def enable_all(self) -> None:
        """Check every row in a configuration that supports enabled flags."""
        if "enabled" not in self.columns:
            self.status.set('This configuration has no "enabled" column')
            return
        enabled_index = self.columns.index("enabled")
        for row in self.rows:
            row[enabled_index] = "true"
        self._render_table()
        self.status.set(f"Enabled {len(self.rows)} configuration row(s)")

    def remove_selected(self) -> None:
        indexes = sorted(
            (self.table.index(item) for item in self.table.selection()), reverse=True
        )
        for index in indexes:
            del self.rows[index]
        if indexes:
            self._render_table()
            self.status.set(f"Removed {len(indexes)} row(s)")

    def _render_table(self) -> None:
        self._close_cell_editor()
        self._clear_load_buttons()
        self.table.delete(*self.table.get_children())
        display_columns = [*self.columns, ACTION_COLUMN]
        self.table.configure(columns=display_columns)

        for column in self.columns:
            heading = column
            if column == self._sort_column:
                heading = f"{column} {'▼' if self._sort_reverse else '▲'}"
            self.table.heading(
                column,
                text=heading,
                command=lambda sort_column=column: self._sort_configuration(sort_column),
            )
            if column == "enabled":
                self.table.column(column, width=72, minwidth=72, stretch=False, anchor=tk.CENTER)
            else:
                self.table.column(column, width=190, minwidth=100, stretch=True)

        self.table.heading(ACTION_COLUMN, text="")
        self.table.column(
            ACTION_COLUMN, width=82, minwidth=82, stretch=False, anchor=tk.CENTER
        )

        enabled_index = self.columns.index("enabled") if "enabled" in self.columns else None
        for row in self.rows:
            values = list(row)
            if enabled_index is not None:
                values[enabled_index] = "✓" if is_enabled(row[enabled_index]) else "☐"
            values.append("")
            self.table.insert("", tk.END, values=values)

        for row_index, item in enumerate(self.table.get_children()):
            already_loaded = self._row_load_key(row_index) in self._loaded_files
            button = LoadButton(
                self.table,
                command=lambda index=row_index: self._load_row(index),
                enabled=not already_loaded,
                background=self._table_field_background(),
            )
            self._load_buttons[item] = button

        self._auto_size_columns()
        self._schedule_idle(self._auto_size_columns)
        self._schedule_load_button_layout()
        self._update_load_all_button()

    def _update_load_all_button(self) -> None:
        """Enable bulk loading only when an enabled, unloaded row exists."""
        enabled_index = self.columns.index("enabled") if "enabled" in self.columns else None
        has_loadable_file = any(
            (enabled_index is None or is_enabled(row[enabled_index]))
            and self._row_load_key(index) not in self._loaded_files
            for index, row in enumerate(self.rows)
        )
        self._load_all_button.configure(
            state=tk.NORMAL if has_loadable_file else tk.DISABLED
        )
        has_disabled_file = enabled_index is not None and any(
            not is_enabled(row[enabled_index]) for row in self.rows
        )
        self._enable_all_button.configure(
            state=tk.NORMAL if has_disabled_file else tk.DISABLED
        )

    def _sort_configuration(self, column: str) -> None:
        """Sort configuration rows by a clicked column header."""
        if column == self._sort_column:
            self._sort_reverse = not self._sort_reverse
        else:
            self._sort_column = column
            self._sort_reverse = False

        column_index = self.columns.index(column)
        self.rows.sort(
            key=lambda row: str(row[column_index]).casefold(),
            reverse=self._sort_reverse,
        )
        self._render_table()
        if self._viewer_frame is not None:
            self._render_artifacts()

    def _auto_size_columns(self) -> None:
        """Fit configuration columns to their header and current values."""
        measure = self._tree_font().measure
        enabled_index = self.columns.index("enabled") if "enabled" in self.columns else None
        widths: dict[str, int] = {}
        for column_index, column in enumerate(self.columns):
            if column == "enabled":
                continue
            values = [column, *(row[column_index] for row in self.rows)]
            widths[column] = max(measure(str(value)) for value in values) + 32

        # File paths benefit most from the spare space in the configuration view.
        fixed_width = 82 + (72 if enabled_index is not None else 0)
        other_width = sum(
            width for column, width in widths.items() if column != "filepath"
        )
        available = self.table.winfo_width() - fixed_width - other_width - 12
        if "filepath" in widths and available > widths["filepath"]:
            widths["filepath"] = available

        for column, width in widths.items():
            minimum = 300 if column == "filepath" else 100
            self.table.column(column, width=max(width, minimum))
        if enabled_index is not None:
            self.table.column("enabled", width=72)

    def _tree_font(self) -> tkfont.Font:
        """Get the active table font, with a fallback for minimal Tcl/Tk builds."""
        style = ttk.Style(self)
        font_name = style.lookup("Treeview", "font") or "TkDefaultFont"
        try:
            return tkfont.Font(self, name=font_name, exists=True)
        except tk.TclError:
            return tkfont.Font(root=self, family="Helvetica", size=13)

    def _table_yview(self, *args: str) -> None:
        self.table.yview(*args)
        self._schedule_load_button_layout()

    def _table_xview(self, *args: str) -> None:
        self.table.xview(*args)
        self._schedule_load_button_layout()

    def _schedule_load_button_layout(self, _event: tk.Event | None = None) -> None:
        self._schedule_idle(self._position_load_buttons)

    def _schedule_idle(self, callback: Any) -> None:
        """Schedule one tracked callback that can be cancelled during shutdown."""
        if self._closing:
            return
        callback_id = ""

        def run() -> None:
            self._after_ids.discard(callback_id)
            if not self._closing:
                callback()

        callback_id = self.after_idle(run)
        self._after_ids.add(callback_id)

    def _position_load_buttons(self) -> None:
        """Place real Load buttons over the action cells for visible rows."""
        action_column = f"#{len(self.columns) + 1}"
        for item, button in self._load_buttons.items():
            bounds = self.table.bbox(item, action_column)
            if not bounds:
                button.place_forget()
                continue
            x, y, width, height = bounds
            button.place(x=x + 4, y=y + 4, width=max(width - 8, 1), height=max(height - 8, 1))

    def _clear_load_buttons(self) -> None:
        for button in self._load_buttons.values():
            button.destroy()
        self._load_buttons.clear()

    def _table_field_background(self) -> str:
        """Match the table field because Canvas widgets cannot be transparent."""
        style = ttk.Style(self)
        return (
            style.lookup("Config.Treeview", "fieldbackground")
            or style.lookup("Treeview", "fieldbackground")
            or self.cget("background")
        )

    def _handle_table_click(self, event: tk.Event) -> str | None:
        if self.table.identify_region(event.x, event.y) != "cell":
            return None
        item = self.table.identify_row(event.y)
        column_id = self.table.identify_column(event.x)
        if not item or not column_id:
            return None
        column_index = int(column_id.removeprefix("#")) - 1
        display_columns = [*self.columns, ACTION_COLUMN]
        if column_index >= len(display_columns):
            return None

        column = display_columns[column_index]
        row_index = self.table.index(item)
        if column == "enabled":
            enabled_index = self.columns.index("enabled")
            self.rows[row_index][enabled_index] = (
                "false" if is_enabled(self.rows[row_index][enabled_index]) else "true"
            )
            self._render_table()
            return "break"
        if column == ACTION_COLUMN:
            return "break"
        return None

    def _load_row(self, row_index: int, *, show_errors: bool = True) -> bool:
        row = dict(zip(self.columns, self.rows[row_index]))
        source = row.get("source", "").strip()
        filepath = row.get("filepath", "").strip()
        loader = LOADERS.get(source.lower())
        if loader is None:
            if show_errors:
                messagebox.showerror(
                    "Unknown source",
                    f'No loader is registered for "{source}". Available: {", ".join(LOADERS)}.',
                )
            return False
        if not filepath:
            if show_errors:
                messagebox.showerror("Missing file", "This row does not specify a filepath.")
            return False

        path = Path(filepath).expanduser()
        if not path.is_absolute():
            path = PROJECT_DIR / path
        try:
            artifacts = loader(path)
        except Exception as error:
            if show_errors:
                messagebox.showerror(
                    f"Unable to load {source}",
                    f"{path}\n\n{type(error).__name__}: {error}",
                )
            return False
        if not isinstance(artifacts, dict):
            artifacts = {"data": artifacts}

        source_key = source.lower()
        file_key = configuration_filepath(path)
        dataset_key = (source_key, file_key)
        subject, session = infer_subject_session(path)
        subject = row.get("subject", "").strip() or subject
        session = row.get("session", "").strip() or session
        self._loaded_files.add(dataset_key)
        self.loaded_artifacts[dataset_key] = artifacts
        self.dataset_entities[dataset_key] = (subject, session)
        extracted_for_source = self.extracted.setdefault(source_key, {})
        for variable, frequency in extracted_variables(artifacts):
            extracted_for_source.setdefault(variable, {})[file_key] = frequency
        self._ensure_viewer()
        self._render_artifacts()
        self.status.set(
            f"Loaded {path.name} — {len(artifacts)} artifact(s) from {source}"
        )
        self._render_table()
        return True

    def _clear_loaded_sources(self) -> None:
        self.extracted.clear()
        self.loaded_artifacts.clear()
        self.dataset_entities.clear()
        self._loaded_files.clear()
        if self._viewer_frame is not None:
            self.panes.forget(self._viewer_frame)
            self._viewer_frame.destroy()
            self._viewer_frame = None

    def _render_artifacts(self) -> None:
        self.artifact_tree.delete(*self.artifact_tree.get_children())
        for source, variables in self.extracted.items():
            source_item = self.artifact_tree.insert(
                "", tk.END, text=source, open=True, values=("",)
            )
            configured_files = self._configured_files_for_source(source)
            for variable, files in sorted(variables.items()):
                frequencies = set(files.values())
                variable_item = self.artifact_tree.insert(
                    source_item,
                    tk.END,
                    text=variable,
                    open=False,
                    values=(self._display_sampling(frequency_summary(frequencies)),),
                )

                for file_key, frequency in dataset_listing(configured_files, files):
                    if frequency is None:
                        self.artifact_tree.insert(
                            variable_item,
                            tk.END,
                            text=file_key,
                            values=("—",),
                            tags=("not_loaded",),
                        )
                    else:
                        self.artifact_tree.insert(
                            variable_item,
                            tk.END,
                            text=file_key,
                            values=(self._display_sampling(frequency),),
                            tags=("dataset_file",),
                        )

    def _update_sampling_heading(self) -> None:
        labels = {
            "frequency": "Sample frequency",
            "period": "Sample period",
            "combined": "Sample frequency / period",
        }
        self.artifact_tree.heading(
            "frequency",
            text=labels[self._sampling_mode],
            command=self._cycle_sampling_mode,
        )

    def _cycle_sampling_mode(self) -> None:
        modes = ("frequency", "period", "combined")
        self._sampling_mode = modes[(modes.index(self._sampling_mode) + 1) % len(modes)]
        self._update_sampling_heading()
        self._render_artifacts()

    def _display_sampling(self, frequency: str) -> str:
        return display_sampling_measure(frequency, self._sampling_mode)

    def _configured_files_for_source(self, source: str) -> list[str]:
        """Return every configured file for a source, enabled or not."""
        if "source" not in self.columns or "filepath" not in self.columns:
            return []
        source_index = self.columns.index("source")
        filepath_index = self.columns.index("filepath")
        configured: list[str] = []
        for row in self.rows:
            if row[source_index].strip().lower() != source.lower():
                continue
            filepath = row[filepath_index].strip()
            if not filepath:
                continue
            path = Path(filepath).expanduser()
            if not path.is_absolute():
                path = PROJECT_DIR / path
            file_key = configuration_filepath(path)
            if file_key not in configured:
                configured.append(file_key)
        return configured

    def loaded_file_rows(self) -> list[tuple[str, str, str, str]]:
        """Return loaded files and entities in configuration-viewer order."""
        rows: list[tuple[str, str, str, str]] = []
        included: set[tuple[str, str]] = set()
        for index, row in enumerate(self.rows):
            dataset_key = self._row_load_key(index)
            if dataset_key in self.loaded_artifacts:
                subject, session = self.dataset_entities.get(
                    dataset_key, ("unknown", "unknown")
                )
                rows.append((subject, session, *dataset_key))
                included.add(dataset_key)

        for dataset_key in sorted(set(self.loaded_artifacts) - included):
            subject, session = self.dataset_entities.get(
                dataset_key, ("unknown", "unknown")
            )
            rows.append((subject, session, *dataset_key))
        return rows

    def loaded_session_groups(
        self,
    ) -> dict[tuple[str, str], list[tuple[str, str]]]:
        """Return the exact groups within which temporal alignment is allowed."""
        return session_alignment_groups(self.dataset_entities)

    def _row_load_key(self, row_index: int) -> tuple[str, str]:
        """Return the normalized source/file identity for a configuration row."""
        row = dict(zip(self.columns, self.rows[row_index]))
        source = row.get("source", "").strip().lower()
        filepath = row.get("filepath", "").strip()
        if not filepath:
            return source, ""
        path = Path(filepath).expanduser()
        if not path.is_absolute():
            path = PROJECT_DIR / path
        return source, configuration_filepath(path)

    def _begin_cell_edit(self, event: tk.Event) -> None:
        item = self.table.identify_row(event.y)
        column_id = self.table.identify_column(event.x)
        if not item or not column_id:
            return
        column_index = int(column_id.removeprefix("#")) - 1
        if column_index >= len(self.columns):
            return
        column = self.columns[column_index]
        if column == "enabled":
            return

        bounds = self.table.bbox(item, column_id)
        if not bounds:
            return
        self._close_cell_editor()
        x, y, width, height = bounds
        editor = ttk.Entry(self.table)
        editor.insert(0, self.rows[self.table.index(item)][column_index])
        editor.select_range(0, tk.END)
        editor.place(x=x, y=y, width=width, height=height)
        self._cell_editor = editor
        editor.focus_set()

        def commit(_event: tk.Event | None = None) -> None:
            if self._cell_editor is not editor:
                return
            row_index = self.table.index(item)
            self.rows[row_index][column_index] = editor.get()
            if column in {"subject", "session"}:
                dataset_key = self._row_load_key(row_index)
                if dataset_key in self.loaded_artifacts:
                    row = dict(zip(self.columns, self.rows[row_index]))
                    inferred = infer_subject_session(row.get("filepath", ""))
                    self.dataset_entities[dataset_key] = (
                        row.get("subject", "").strip() or inferred[0],
                        row.get("session", "").strip() or inferred[1],
                    )
            self._close_cell_editor()
            self._render_table()

        editor.bind("<Return>", commit)
        editor.bind("<FocusOut>", commit)
        editor.bind("<Escape>", lambda _event: self._close_cell_editor())

    def _close_cell_editor(self) -> None:
        editor = self._cell_editor
        self._cell_editor = None
        if editor is not None:
            editor.destroy()

    def close(self) -> None:
        """Stop the event loop and release all Tk resources."""
        if self._closing:
            return
        self._closing = True
        try:
            self.withdraw()
        except tk.TclError:
            pass

        for callback_id in tuple(self._after_ids):
            try:
                self.after_cancel(callback_id)
            except tk.TclError:
                pass
        self._after_ids.clear()

        self._close_cell_editor()
        self._clear_load_buttons()

        for sequence in (
            "<Control-n>",
            "<Control-o>",
            "<Control-s>",
            "<Command-q>",
            "<Control-q>",
        ):
            try:
                self.unbind_all(sequence)
            except tk.TclError:
                pass

        try:
            current_grab = self.grab_current()
            if current_grab is not None:
                current_grab.grab_release()
        except tk.TclError:
            pass

        # Destroy secondary windows explicitly before releasing the root Tcl app.
        for child in tuple(self.winfo_children()):
            if isinstance(child, tk.Toplevel):
                try:
                    child.destroy()
                except tk.TclError:
                    pass

        try:
            self.quit()
        finally:
            try:
                self.destroy()
            except tk.TclError:
                pass


def main() -> None:
    app = HarmonizeGUI()
    try:
        app.mainloop()
    finally:
        # close() normally destroys the interpreter. The guard handles exits caused
        # by an exception or an external call to quit().
        if not app._closing:
            app.close()


if __name__ == "__main__":
    main()
