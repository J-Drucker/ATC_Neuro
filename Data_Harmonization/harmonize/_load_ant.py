import pyxdf
import mne

# Load all streams from the XDF file
streams, header = pyxdf.load_xdf("your_file.xdf")

# Extract the first stream (typically your EEG data)
eeg_stream = streams[0]
data = eeg_stream["time_series"].T
sfreq = float(eeg_stream["info"]["nominal_srate"][0])

# Convert to an MNE Raw object for analysis
info = mne.create_info(ch_names=data.shape[0], sfreq=sfreq, ch_types="eeg")
raw = mne.io.RawArray(data, info)
