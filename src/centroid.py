import numpy as np

def centroid_com(data):
    """
    Computes the centroid of an image using the center of mass algorithm.

    Args:
        data (np.ndarray): A 2D numpy array representing the image.

    Returns:
        tuple: A tuple containing the (y, x) coordinates of the centroid.
    """
    total_intensity = np.sum(data)
    if total_intensity == 0:
        return (data.shape[0] / 2, data.shape[1] / 2) # Return center if image is blank

    y_indices, x_indices = np.indices(data.shape)

    y_centroid = np.sum(y_indices * data) / total_intensity
    x_centroid = np.sum(x_indices * data) / total_intensity

    return y_centroid, x_centroid

def threshold_image(image, threshold):
    """
    Applies a threshold to an image.

    Args:
        image (np.ndarray): The input image.
        threshold (float): The threshold value.

    Returns:
        np.ndarray: The thresholded image.
    """
    thresholded_image = image.copy()
    thresholded_image[thresholded_image < threshold] = 0
    return thresholded_image

from scipy.optimize import curve_fit

def gaussian_2d(coords, amplitude, y0, x0, sigma):
    """A 2D Gaussian function."""
    y, x = coords
    y0 = float(y0)
    x0 = float(x0)
    g = amplitude * np.exp(-((x - x0)**2 + (y - y0)**2) / (2 * sigma**2))
    return g.ravel()

def centroid_gaussian_fit(data):
    """
    Computes the centroid of an image by fitting a 2D Gaussian.

    Args:
        data (np.ndarray): A 2D numpy array representing the image.

    Returns:
        tuple: A tuple containing the (y, x) coordinates of the centroid.
    """
    # Create coordinate grid
    y, x = np.indices(data.shape)

    # Initial guess for the parameters
    initial_y, initial_x = centroid_com(data)
    initial_amplitude = np.max(data)
    if initial_amplitude == 0: # Handle blank images
        return initial_y, initial_x
    initial_sigma = 5.0 # A reasonable guess

    initial_guess = (initial_amplitude, initial_y, initial_x, initial_sigma)

    # Ravel the data for fitting
    data_rav = data.ravel()

    # Define bounds for the parameters to improve stability
    bounds = (
        [0, 0, 0, 0], # Lower bounds
        [2 * initial_amplitude, data.shape[0], data.shape[1], np.max(data.shape)] # Upper bounds
    )

    try:
        # Fit the Gaussian
        popt, _ = curve_fit(gaussian_2d, (y, x), data_rav, p0=initial_guess, bounds=bounds)

        # Extract the centroid coordinates
        _, y_cen, x_cen, _ = popt
        return y_cen, x_cen
    except (RuntimeError, ValueError):
        # If the fit fails, fall back to center of mass
        return centroid_com(data)
