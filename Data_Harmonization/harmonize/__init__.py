"""Tools for harmonizing ATC data."""

from .io import load_ufa, load_varjo

from os.path import dirname, join

dir_root = dirname(dirname(__file__))

filename_ufa = '2026-07-23_150320-KAAC-5_SCENARIO_ LOCAL.json'
filename_varjo = 'varjo_gaze_output_2026-07-23_16-02-00-037.csv'
filename_ant = 'sub-megan_ses-S001_task-Default_run-001_eeg.xdf'
filepath_ufa = join(dir_root,'data','UFA_Data',filename_ufa)
filepath_varjo = join(dir_root,'data','Varjo_Data',filename_varjo)
filepath_ant = join(dir_root,'data','ANT_Data',filename_ant)

__all__ = ["load_ufa", "load_varjo"]
__version__ = "0.1.0"
