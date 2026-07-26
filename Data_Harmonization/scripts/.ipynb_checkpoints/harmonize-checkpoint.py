import pandas as pd
import numpy as np
import json
from os import mkdir
from os.path import dirname, join

filename_ufa = '2026-07-23_150320-KAAC-5_SCENARIO_ LOCAL.json'

dir_root = dirname(dirname(__file__))
filepath_ufa = join(dir_root,'data','UFA_Data',filename_ufa)

def load_ufa(filepath):
    
    # Open the data file
    with open(filepath, "r") as f:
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