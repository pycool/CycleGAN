# Dicom I/O 

import pydicom
from joblib import Parallel, delayed
from datetime import datetime
import numpy as np
import os
import operator

def get_file_info(study_file):
    '''Parse info for Patient ID, Course ID, Fraction ID, Treatment Site, and Acquisition Number from file name
    
    Args:
        mr_file: file with study IDs embedded in name (ex. 'CT.PT0001.C1.LUNG.FX0.0.00.0000.0000.dcm')
    
    Returns:
        info: dictionary containing keys for 'pt_fx_id', 'pt_id', 'course_id', 'site', 'fx_id', 'acquisition_num', and 'file_path'
    '''
    info = {}
    fname_tokens = os.path.basename(study_file).split('.')[:-1]
    info['pt_fx_id'] = '.'.join(fname_tokens[1:6])
    info['pt_id'] = fname_tokens[1]
    info['course_id'] = fname_tokens[2]
    info['site'] = fname_tokens[3]
    info['fx_id'] = fname_tokens[4] + '.' + fname_tokens[5]
    info['acquisition_num'] = int(fname_tokens[-1])
    info['file_path'] = study_file
    return info

def parse_datetime(ds):
    ds_date_str = ds.AcquisitionDate
    year = int(ds_date_str[:4])
    month = int(ds_date_str[4:6])
    day = int(ds_date_str[6:])
    
    ds_time_str = ds.AcquisitionTime
    hour = int(ds_time_str[:2])
    minute = int(ds_time_str[2:4])
    second = int(ds_time_str[4:6])
    microsecond = int(ds_time_str[7:])
    return datetime(year, month, day, hour, minute, second, microsecond)

def read_mr_cine_dicom_img_and_time(fname, flip_horizontal=True):
    ds = pydicom.dcmread(fname) 
    time = parse_datetime(ds)
    pixel_array = ds.pixel_array
    if flip_horizontal:
        pixel_array = np.fliplr(pixel_array)
    return (time, pixel_array)

def read_dicom_img(fname, flip_horizontal=False):
    ds = pydicom.dcmread(fname) 
    pixel_array = ds.pixel_array
    if flip_horizontal:
        pixel_array = np.fliplr(pixel_array)
    return pixel_array

def read_dicom_imgs(files, n_jobs=16):
    return Parallel(n_jobs=n_jobs)(delayed(read_dicom_img)(fname) for fname in files)


def dicom_img_intensity_quantiles(fname, quantiles=[0,0.0001,0.001,0.01,0.1,0.5,0.9,0.99,0.999,0.9999,1]):
    ds = pydicom.dcmread(fname) 
    pixel_array = ds.pixel_array
    return np.quantile(pixel_array.flatten(), quantiles)

def dicom_img_intensity_quantiles_batch(files, n_jobs=16):
    return Parallel(n_jobs=n_jobs)(delayed(dicom_img_intensity_quantiles)(fname) for fname in files)

# Notebook Animations

import matplotlib.pyplot as plt
from ipywidgets import interact, interactive, fixed, interact_manual
import ipywidgets as widgets

def show_image_at_index(imgs, t, vmin, vmax):
    plt.figure(figsize = (8,8))
    if vmin is not None:
        plt.imshow(imgs[t], cmap='gray', vmin=vmin, vmax=vmax)
    else:
        plt.imshow(imgs[t], cmap='gray')
    
def play_widget(imgs, vmin=None, vmax=None):
    
    play = widgets.Play(
        value=0,
        min=0,
        max=len(imgs)-1,
        step=1,
        interval=125, # 125 ms, 8 fps
        description="Press play",
        disabled=False
    )
    
    slider = widgets.IntSlider(min=1, max=len(imgs))
    widgets.jslink((play, 'value'), (slider, 'value'))
    interact(show_image_at_index, imgs=widgets.fixed(imgs), t=play,  vmin=widgets.fixed(vmin), vmax=widgets.fixed(vmax))
    return widgets.HBox([play, slider])

# General

def partition_list(ls, size, step=None):
    assert (len(ls)+1) > size > 0, "size should be between 1 and len(ls)"
    if step is None:
        step = size
    return [ls[i : i + size] for i in range(0, len(ls)-(size-1), step)]


# Image Processing
from skimage.morphology import disk 
from skimage.filters import median
from skimage.metrics import mean_squared_error

def median_filter_imgs(imgs, kernel_size=1):
    return Parallel(n_jobs=16)(delayed(median)(img, disk(kernel_size)) for img in imgs)

def mse_framewise(frames):
    return [mean_squared_error(prev, curr) for prev, curr in zip(frames, frames[1:])]

def mse_ref_frame(frames, ref_frame_idx):
    ref_imgs = [frames[ref_frame_idx]] * len(frames)
    return [mean_squared_error(prev, curr) for prev, curr in zip(frames, ref_imgs)]

def mse_ref_frames(frames, ref_frames):
    return [mean_squared_error(prev, curr) for prev, curr in zip(frames, ref_frames)]

def crop_nd_array(arr, bounding):
    start = tuple(map(lambda a, da: a//2-da//2, arr.shape, bounding))
    end = tuple(map(operator.add, start, bounding))
    slices = tuple(map(slice, start, end))
    return arr[slices]