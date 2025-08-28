import numpy as np


def center_crop_volume(volume, crop_spec):
    """
    Center crop a 3D numpy volume by amounts specified in spec 

    Args:
        vol: input 3D numpy array
        crop_spec: list of integers to crop [z,y,x] dimensions of volume 
    
    Returns:
        Cropped volume
    """
    assert len(volume.shape) == 3 and len(crop_spec) == 3

    z_size = volume.shape[0]
    y_size = volume.shape[1]
    x_size = volume.shape[2]
    
    z_crop = int(crop_spec[0]/2)
    y_crop = int(crop_spec[1]/2)
    x_crop = int(crop_spec[2]/2)
    
    assert z_crop >=0 and y_crop >=0 and x_crop >=0 
    
    return volume[0+z_crop:z_size-z_crop, 0+y_crop:y_size-y_crop, 0+x_crop:x_size-x_crop]

def center_pad_volume(volume, pad_spec):
    """
    Center padding of a 3D numpy volume by amounts specified in spec 

    Args:
        vol: input 3D numpy array
        pad_spec: list of integers to pad [z,y,x] dimensions of volume

    Returns:
        Padded volume
    """
    assert len(volume.shape) == 3 and len(pad_spec) == 3

    z_size = volume.shape[0]
    y_size = volume.shape[1]
    x_size = volume.shape[2]
    
    z_pad = int(pad_spec[0]/2)
    y_pad = int(pad_spec[1]/2)
    x_pad = int(pad_spec[2]/2)
    
    return np.pad(volume, ((z_pad,z_pad),(y_pad,y_pad),(x_pad,x_pad)), 'minimum')