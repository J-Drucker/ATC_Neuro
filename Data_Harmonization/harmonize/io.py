"""Load and normalize UFA JSON exports."""

import json
from pathlib import Path

import pandas as pd


def load_ufa(filepath):
    """Load a UFA JSON export into named pandas objects."""
    filepath = Path(filepath)
    
    # Open the data file
    with filepath.open(encoding="utf-8") as f:
        data_raw = json.load(f)
    
    # Initialize
    data = {}
    
    # The aircraft and their characteristics
    data['aircraft'] = pd.Series(
        data={i:a['callsign'] for i,a in enumerate(data_raw['aircraft'])},
        dtype=str, name='callsign').rename_axis('aircraft_id').reset_index().set_index('callsign')
    
    # Get the frame-by-frame data. It's not available for all aircraft; for those, we'll add a row of NaN
    data['frames'] = pd.concat((
        data['aircraft'][[]], # Add some null rows for the aircraft without frame-by-frame data
        pd.concat(
            objs={a['callsign']: pd.DataFrame(
                a.get('dataStreams',None)) for a in data_raw['aircraft']},
            names=['callsign','_']
        ).droplevel('_',0)), axis=0)
    
    # Constants for the environment and exercise
    data['constants'] = pd.Series(
        {k:v for k,v in data_raw['environment'].items() if not k in [
            'gates',
            'runways'
        ]} | data_raw['simulation']
    )
    
    # Gates and Runways, possibly other airport features
    for feature in ['gates','runways']:
        data[feature] = pd.DataFrame(data_raw['environment'][feature])
        try:
            data[feature].set_index(feature[0:-1], inplace=True)
        except:
            print(f"Couldn't find {feature} for the index. Probably OK")
    
    data['weather'] = pd.DataFrame(data_raw['weather']).rename_axis('weather_event_id', axis=0).set_index('time', append=True)
    
    data['aircraft'] = []
    data['events'] = []
    for a in data_raw['aircraft']:
        # The aircraft's identify and specs
        df_specs = pd.DataFrame(
            {('specs',k):v for k,v in a.items() if not k in [
                'callsign',
                'events',
                'flightPlan',
                'dataStreams',
            ]},
            index=pd.Index([a['callsign']], name='callsign')
        )
    
        # Aircraft-specific flightplan
        df_flightplan = pd.DataFrame(
            {('flightplan',k):v for k,v in a['flightPlan'].items()},
            index=pd.Index([a['callsign']], name='callsign')
        )
    
        # Combine the aircraft specs and flightplan
        data['aircraft'].append(pd.concat((df_specs,df_flightplan), axis=1))
        
        # Events from when the aircraft does something (or had something happen to it)
        if a.get('events', False):
            data['events'].append(
                pd.DataFrame(a['events'], 
                             index=pd.Index(
                                 data=[a['callsign']]*len(a['events']),
                                 name=('callsign')              
                             )
                            )
            )
        
                
        # data['events'].append(pd.concat(events, axis=0))
    data['aircraft'] = pd.concat(data['aircraft'], axis=0)
    data['events'] = pd.concat(data['events'], axis=0).set_index('time', append=True)

    return data


def load_varjo(filepath):
    # Open the data file
    with open(filepath, "r") as f:
        data_raw = pd.read_csv(f)

    # Drop the extraneous columns
    df = data_raw.drop(columns=[col for col in data_raw.columns if col in [
        'raw_timestamp', 'relative_to_unix_epoch_timestamp',
        'relative_to_video_first_frame_timestamp', 'REMOVED_left_pupil_size', 'REMOVED_right_pupil_size'
    ]])

    # Use timestamp (UNIX) and frame number (Varjo) as the index
    df['timestamp'] = pd.to_datetime(data_raw['relative_to_unix_epoch_timestamp'], unit='ns')
    df.set_index(['timestamp', 'frame_number'], inplace=True)

    # The variables fall into three categories: gaze (where you're looking), pupilometry (pupil and iris diameter), and eye openness.
    # We'll call these "gaze", "pupil", and "blink" for clarity
    def assign_category_to_variable(var):
        if ('gaze' in var):
            return 'gaze'
        elif ('pupil' in var) or ('iris' in var):
            return 'pupil'
        elif 'openness' in var:
            return 'blink'
        else:
            return 'gaze'

    # The columns are just variable names now. Add these category labels and sort by them
    df.columns = pd.MultiIndex.from_arrays((
        [assign_category_to_variable(col) for col in df.columns],
        df.columns
    ), names=['category', 'variable'])
    df = df.sort_index(level='category', axis=1)

    # Return in a dictionary just in case we decide to make things more complicated at some point
    return {'eye_tracking': df}
